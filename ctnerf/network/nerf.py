"NeRF 神经网络结构"

from abc import ABC, abstractmethod
from torch import nn

from ctnerf.encoder.encoder import Encoder

class NeRF(nn.Module, ABC):
    "NeRF 神经网络"
    def __init__(self, name, encoder: Encoder):
        super().__init__()
        self.name = name
        self.encoder = encoder

    @abstractmethod
    def get_config(self) -> dict[str, dict]:
        "获取模型参数"
        config = {
            "encoder": self.encoder.get_config(),
            "network": {
                "name": self.name
            }
        }
        return config

    @property
    def device(self):
        "获取 device"
        return next(self.parameters()).device

    @property
    def dim(self):
        "获取维度信息"
        return self.encoder.dim
