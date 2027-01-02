"""
tiny-cuda-nn 融合后端的 NeRF 网络封装.

把 hash 编码与 MLP 融合进 tiny-cuda-nn 的 kernel (warp 协作 + Tensor Core + FP16), 提升训练速度.

Classes
-------
TcnnNeRF
    tiny-cuda-nn 融合编码与 MLP 的 NeRF 网络
"""

import copy
import warnings

import torch
from torch import nn

from ctnerf.network.nerf import NeRF
from ctnerf.encoder.encoder import Encoder

try:
    import tinycudann as tcnn
    _TCNN_IMPORT_ERROR = None
except ImportError as e:
    tcnn = None
    _TCNN_IMPORT_ERROR = str(e)


def tcnn_available() -> bool:
    "返回 tcnn 绑定是否可用"
    return tcnn is not None


def tcnn_install_hint() -> str:
    "Return the install hint for the tcnn torch binding."
    return (
        "tiny-cuda-nn binding not installed: "
        "pip install --no-build-isolation "
        '"git+https://github.com/NVlabs/tiny-cuda-nn.git@2e757bb'
        '#subdirectory=bindings/torch" '
        "(see the README for arch / driver-library build hints)"
    )


# Hash 编码器默认参数
_HASH_ENCODER_DEFAULTS = {
    "levels": 16,
    "features_per_level": 2,
    "log2_hashmap_size": 16,
    "base_resolution": 16,
    "per_level_scale": 1.5,
}

def hash_encoding_config(encoder_kwargs=None) -> dict:
    "获取 tcnn 的 encoding_config"
    kw = dict(_HASH_ENCODER_DEFAULTS)
    kw.update(encoder_kwargs or {})
    return {
        "otype": "Grid",
        "n_levels": kw["levels"],
        "n_features_per_level": kw["features_per_level"],
        "log2_hashmap_size": kw["log2_hashmap_size"],
        "base_resolution": kw["base_resolution"],
        "per_level_scale": kw["per_level_scale"],
    }


class _TcnnEncoderStub(Encoder):
    "tcnn 后端已把编码器与网络本身融合, 该类仅用于占位满足接口"

    def __init__(self, dim, extra_config=None):
        super().__init__("tcnn", dim)
        self.extra_config = extra_config or {}

    def embed(self, x):
        "不允许单独调用 (编码已融合在网络内)"
        raise RuntimeError(
            "the tcnn backend fuses encoding into the network; "
            "embed() must not be called directly")

    def get_input_dim(self) -> int:
        "返回输入坐标维数"
        return self.dim

    def get_config(self) -> dict:
        "返回编码配置"
        return super().get_config() | self.extra_config


class TcnnNeRF(NeRF):
    """
    tiny-cuda-nn 融合后端的 NeRF 网络.

    Attributes
    ----------
        name : str
            网络名称
        encoder : Encoder
            编码器, 仅用于占位
        network_config, encoding_config : dict
            网络与编码器的参数
    """

    def __init__(self, encoder=None, dim=2, encoding_config=None,
                 depth=2, width=64, seed=42, jit_fusion=True,
                 hidden_activation="LeakyReLU",
                 last_activation=nn.Softplus(beta=10)):
        """
        构造 tcnn 融合网络.

        Arguments
        ---------
            encoder : Encoder | None
                占位编码器适配 (为 None 时按 dim 构造空占位)
            dim : int
                输入坐标维数
            encoding_config : dict
                tcnn 的编码配置
            depth : int
                网络层数, 默认值为 2
            width : int
                每层神经元数量, 仅支持 16 / 32 / 64 / 128, 默认值为 64
            seed : int
                参数随机初始化种子
            jit_fusion : bool
                是否启用 tcnn 的 JIT 融合, 默认值为 True
            hidden_activation : str
                tcnn 隐藏激活名, 默认为 LeakyReLU(0.01)
            last_activation : nn.Module
                最后一层的激活函数, 默认值为 Softplus(beta=10)
        """
        # tcnn 可用校验
        if tcnn is None:
            raise ValueError(
                f"model_name='tcnn' requires the tiny-cuda-nn binding. "
                f"Import error: {_TCNN_IMPORT_ERROR}. {tcnn_install_hint()}")
        if not torch.cuda.is_available():
            raise ValueError(
                "model_name='tcnn' requires CUDA (the tcnn kernels are GPU-only)")
        # JIT 融合可用性校验
        self.jit_fusion = bool(jit_fusion) and tcnn.supports_jit_fusion()
        if jit_fusion and not tcnn.supports_jit_fusion():
            warnings.warn(
                "JIT fusion is not supported by this tcnn build / environment; "
                "falling back to the standard path")
        # 网络宽度校验
        if width not in (16, 32, 64, 128):
            raise ValueError(
                f"FullyFusedMLP only supports n_neurons in (16, 32, 64, 128), "
                f"got: {width}")
        # 编码器构造
        base_cfg = encoding_config or hash_encoding_config()
        enc = encoder if encoder is not None else _TcnnEncoderStub(dim, {"encoding": base_cfg})
        super().__init__("tcnn", enc)
        self.encoding_config = base_cfg
        # 网络结构
        self.network_config = {
            "otype": "FullyFusedMLP",
            "activation": hidden_activation,
            "output_activation": "None",
            "n_neurons": width,
            "n_hidden_layers": depth,
        }
        self.net = tcnn.NetworkWithInputEncoding(
            n_input_dims=dim,
            n_output_dims=1,
            encoding_config=base_cfg,
            network_config=self.network_config,
            seed=seed,
        )
        self.out_act = last_activation
        # JIT 融合开关
        self.net.jit_fusion = self.jit_fusion

    def __deepcopy__(self, memo):
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            setattr(clone, key, copy.deepcopy(value, memo))
        # 深拷贝后需重新应用 JIT 融合开关
        clone.net.jit_fusion = self.jit_fusion
        return clone

    def forward(self, x):
        """
        前向传播.

        Arguments
        ---------
            x : Tensor, shape (N, dim)
                输入坐标

        Returns
        -------
            mu : Tensor, shape (N, 1)
                输出的衰减系数值
        """
        # tcnn 输出为 FP16, 转回 FP32 以对接本包的 FP32 训练链路
        return self.out_act(self.net(x).float())

    def get_config(self):
        "获取模型配置"
        config = super().get_config()
        config["network"].update({
            "encoding": self.encoding_config,
            "mlp": self.network_config,
            "jit_fusion": self.jit_fusion,
        })
        return config
