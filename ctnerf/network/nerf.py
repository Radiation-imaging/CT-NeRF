"""
NeRF 神经网络抽象基类模块.

该模块定义 NeRF 神经网络的抽象基类, 供具体的 NeRF 网络继承.

Classes
-------
NeRF
    NeRF 神经网络抽象基类
"""

from abc import ABC, abstractmethod
import torch
from torch import nn

from ctnerf.encoder.encoder import Encoder



class NeRF(nn.Module, ABC):
    """
    NeRF 神经网络抽象基类.

    该类定义了 NeRF 网络的基本接口, 包括前向传播和获取配置的方法.
    所有具体的 NeRF 网络实现都应继承自该类.

    Attributes
    ----------
        name : str
            网络名称
        encoder : Encoder
            编码器实例
    """

    def __init__(self, name, encoder: Encoder):
        super().__init__()
        self.name = name
        self.encoder = encoder

    @abstractmethod
    def get_config(self) -> dict[str, dict]:
        "获取模型配置"
        config = {
            "encoder": self.encoder.get_config(),
            "network": {
                "name": self.name
            }
        }
        return config

    @property
    def device(self) -> torch.device:
        "获取当前计算设备"
        return next(self.parameters()).device

    @property
    def dim(self) -> int:
        "获取维度信息"
        return self.encoder.dim
