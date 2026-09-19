"""
经典 NeRF 神经网络模块.

该模块实现经典的 NeRF 神经网络结构, 采用 MLP 架构, 支持 skip connection.

Classes
-------
ClassicNeRF
    经典的多层感知机 NeRF 网络
"""

import torch
from torch import Tensor
from torch import nn

from ctnerf.network.nerf import NeRF
from ctnerf.encoder.encoder import Encoder



class ClassicNeRF(NeRF):
    """
    经典的 NeRF 神经网络.

    采用多层感知机架构, 支持 skip connection, 参考原始 NeRF 论文实现.

    Attributes
    ----------
        name : str
            网络名称
        encoder : Encoder
            编码器实例
        depth : int
            网络层数
        width : int
            每层神经元数量
        skips : list
            skip connection 的层索引列表
    """

    def __init__(self, encoder: Encoder, depth=8, skips=[4], width=128):
        """
        构造 ClassicNeRF 网络.

        Arguments
        ---------
            encoder : Encoder
                编码器实例
            depth : int
                网络层数, 默认值为 8
            skips : list
                skip connection 的层索引列表, 默认值为 [4]
            width : int
                每层神经元数量, 默认值为 128
        """
        super().__init__("classic", encoder)
        self.depth = depth
        self.width = width
        self.skips = skips
        input_dim = self.encoder.get_input_dim()
        self.linears = nn.ModuleList(
            [nn.Linear(input_dim, width)] +
            [nn.Linear(width, width) if i not in skips else nn.Linear(width + input_dim, width)
             for i in range(depth-1)])
        self.output_linear = nn.Linear(width, 1)

    def forward(self, x:Tensor):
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
        inputs = self.encoder.embed(x)
        x = inputs
        for i in range(self.depth):
            x = self.linears[i](x)
            x = nn.functional.relu(x)
            if i in self.skips:
                x = torch.cat([inputs, x], -1)
        outputs = self.output_linear(x)
        return nn.functional.relu(outputs)

    def get_config(self):
        "获取模型配置"
        config = super().get_config()
        config["network"].update({
            "depth": self.depth,
            "width": self.width,
            "skips": self.skips
        })
        return config
