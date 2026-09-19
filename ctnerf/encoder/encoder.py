"""
编码器抽象基类模块.

该模块定义编码器的抽象基类, 所有具体的编码器实现都应继承自该类.

Classes
-------
Encoder
    编码器抽象基类
"""

from abc import ABC, abstractmethod
from torch import Tensor



class Encoder(ABC):
    """
    编码器抽象基类.

    该类定义了编码器的基本接口, 包括编码和获取配置的方法.
    所有具体的编码器实现都应继承自该类.

    Attributes
    ----------
        name : str
            编码器名称
        dim : int
            空间维度
    """

    def __init__(self, name, dim):
        super().__init__()
        self.name = name
        self.dim = dim

    @abstractmethod
    def embed(self, x:Tensor) -> Tensor:
        """
        编码坐标.

        Arguments
        ---------
            x : Tensor, shape (N, dim)
                输入的空间坐标

        Returns
        -------
            y : Tensor, shape (N, feature_dim)
                编码后的特征向量
        """

    @abstractmethod
    def get_input_dim(self) -> int:
        "获取编码后的向量维数"

    @abstractmethod
    def get_config(self) -> dict:
        "获取编码器参数"
        return {
            "name": self.name,
            "dim": self.dim
        }
