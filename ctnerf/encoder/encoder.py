"编码器"

from abc import ABC, abstractmethod
from torch import Tensor

class Encoder(ABC):
    "编码器"
    def __init__(self, name, dim):
        super().__init__()
        self.name = name
        self.dim = dim

    @abstractmethod
    def embed(self, x:Tensor) -> Tensor:
        "编码"

    @abstractmethod
    def get_input_dim(self) -> int:
        "获取编码后的向量维数"

    @abstractmethod
    def get_config(self) -> dict:
        "获取编码器参数"
        return {
            "encoder_name": self.name,
            "dim": self.dim
        }
