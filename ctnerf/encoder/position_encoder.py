"""
位置编码器模块.

该模块实现基于傅里叶频率的位置编码器, 将空间坐标映射到高维频率空间.

Classes
-------
PositionEncoder
    基于 Fourier 频率的位置编码器
"""

import math
import torch
from torch import Tensor

from ctnerf.encoder.encoder import Encoder



class PositionEncoder(Encoder):
    """
    位置编码器, 使用 Fourier 频率编码.

    将空间坐标通过正弦和余弦函数映射到高维频率空间.

    Attributes
    ----------
        name : str
            编码器名称
        dim : int
            空间维度
        l : int
            频率层数
    """

    def __init__(self, dim, l=10):
        super().__init__("position", dim)
        self.l = l

    def embed(self, x: Tensor) -> Tensor:
        """
        使用频率编码坐标.

        Arguments
        ---------
            x : Tensor, shape (N, dim)
                输入的空间坐标

        Returns
        -------
            y : Tensor, shape (N, feature_dim)
                编码后的特征向量
        """
        freqs = 2 ** torch.arange(self.l, device=x.device) * math.pi
        x_exp = x[:, None, :] * freqs[:, None]
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        return torch.cat([x, sin.view(x.size(0), -1), cos.view(x.size(0), -1)], dim=-1)

    def get_input_dim(self) -> int:
        "获取编码后的向量维数"
        return self.dim * (2 * self.l + 1)

    def get_config(self) -> dict:
        "获取编码器参数"
        return super().get_config() | {
            "encoder_name": "position",
            "L": self.l
        }
