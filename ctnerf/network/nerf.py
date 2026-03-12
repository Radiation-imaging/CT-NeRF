"NeRF 神经网络结构"

from abc import ABC, abstractmethod
from torch import nn

from nerf.encoder.encoder import Encoder

class NeRF(nn.Module, ABC):
    "NeRF 神经网络"
    def __init__(self, encoder: Encoder):
        super().__init__()
        self.encoder = encoder

    @abstractmethod
    def get_config(self) -> dict:
        "获取模型参数"
