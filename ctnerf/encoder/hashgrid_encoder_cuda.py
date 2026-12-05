"""
使用 CUDA 实现的 Hash Grid 编码器模块

该模块实现基于 CUDA 加速的 Hash Grid 空间编码器, 通过 CUDA 核函数实现前向传播和反向传播.

Classes
-------
HashGridFunction
    Hash Table 用于前向传播与反向传播的辅助类
HashGridEncoderCUDA
    使用 CUDA 实现的 Hash Grid 编码器
"""

import torch
from torch import nn, Tensor

from ctnerf.encoder.encoder import Encoder

from ctnerf.encoder.hashgrid_cuda import hashgrid_cuda



class HashGridFunction(torch.autograd.Function):
    "Hash Table 用于前向传播与反向传播的辅助类"
    @staticmethod
    def forward(ctx, x, table, offsets, primes,
                dim, levels, hashmap_size,
                feat_per_level,
                base_resolution, per_level_scale):
        """
        前向传播.

        Parameters
        ----------
            x : Tensor, shape (N, dim)
                输入坐标
            table : Tensor
                Hash 表参数
            offsets : Tensor, shape (2**dim, dim)
                体素顶点偏移量
            primes : Tensor, shape (dim, )
                Hash 所用的大质数
            dim : int
                空间维度
            levels : int
                编码层数
            hashmap_size : int
                Hash 表大小
            feat_per_level : int
                每层特征维度
            base_resolution : int
                基础分辨率
            per_level_scale : float
                每层分辨率缩放因子

        Returns
        -------
            out : Tensor
                编码后的特征向量
        """
        out = hashgrid_cuda.forward(
            x, table, offsets, primes,
            dim, levels, hashmap_size,
            feat_per_level,
            base_resolution, per_level_scale
        )
        ctx.save_for_backward(x, table, offsets, primes)
        ctx.params = (
            dim, levels, hashmap_size,
            feat_per_level,
            base_resolution, per_level_scale
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        """
        反向传播.

        同时支持对 hash 表参数与对输入坐标 x 的梯度,
        后者供位姿自校准 / 可微几何等场景使用.

        Parameters
        ----------
            grad_out : Tensor
                梯度输出

        Returns
        -------
            grad_in : tuple
                各输入参数的梯度
        """
        x, table, offsets, primes = ctx.saved_tensors
        dim, levels, hashmap_size, feat_per_level, \
        base_resolution, per_level_scale = ctx.params
        grad_out = grad_out.contiguous()
        grad_x = grad_table = None
        if ctx.needs_input_grad[0]:
            grad_x = hashgrid_cuda.grad_input(
                x, grad_out, table, offsets, primes,
                dim, levels, hashmap_size,
                feat_per_level,
                base_resolution, per_level_scale
            )
        if ctx.needs_input_grad[1]:
            grad_table = hashgrid_cuda.backward(
                x, grad_out,
                offsets, primes,
                dim, levels, hashmap_size,
                feat_per_level,
                base_resolution, per_level_scale
            )
        return (
            grad_x,
            grad_table,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )


class HashGridEncoderCUDA(Encoder, nn.Module):
    """
    使用 CUDA 实现的 Hash Grid 编码器.

    使用多分辨率哈希表存储特征, 并通过插值计算坐标编码.

    Attributes
    ----------
        name : str
            编码器名称
        dim : int
            空间维度
        levels : int
            编码层数
        features_per_level : int
            每层特征维度
        hashmap_size : int
            Hash 表大小
        base_resolution : int
            基础分辨率
        per_level_scale : float
            每层分辨率缩放因子
    """

    def __init__(
        self,
        dim,
        levels = 16,
        features_per_level = 2,
        log2_hashmap_size = 16,
        base_resolution = 16,
        per_level_scale = 1.5
    ):
        super().__init__("hash_cuda", dim)
        # 参数存储
        self.levels = levels
        self.features_per_level = features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.hashmap_size = 2 ** log2_hashmap_size
        self.base_resolution = base_resolution
        self.per_level_scale = per_level_scale
        # hash 表参数
        table_shape = (
            levels * self.hashmap_size,
            features_per_level
        )
        self.hash_tables = nn.Parameter(
            torch.randn(*table_shape) * 1e-4
        )
        # 体素顶点数量
        self.n_vertices = 2 ** dim
        # 顶点offset
        offsets = None
        if dim == 2:
            offsets = torch.tensor([
                [0,0], [0,1],
                [1,0], [1,1]
            ], dtype=torch.int32)
        elif dim == 3:
            offsets = torch.tensor([
                [0,0,0], [0,0,1],
                [0,1,0], [0,1,1],
                [1,0,0], [1,0,1],
                [1,1,0], [1,1,1]
            ], dtype=torch.int32)
        self.register_buffer("offsets", offsets)
        # hash 所用的大质数
        primes = None
        if dim == 2:
            primes = torch.tensor([1, 2654435761], dtype=torch.int64)
        elif dim == 3:
            primes = torch.tensor([1, 2654435761, 805459861], dtype=torch.int64)
        self.register_buffer("primes", primes)

    def embed(self, x: Tensor) -> Tensor:
        """
        把坐标映射为 hash 编码.

        Parameters
        ----------
            x : Tensor, shape (N, dim)
                输入的空间坐标

        Returns
        -------
            y : Tensor, shape (N, levels * features_per_level)
                编码后的特征向量
        """
        out = HashGridFunction.apply(
            x,
            self.hash_tables,
            self.offsets,
            self.primes,
            self.dim,
            self.levels,
            self.hashmap_size,
            self.features_per_level,
            self.base_resolution,
            self.per_level_scale
        )
        return out

    def get_input_dim(self) -> int:
        "获取编码后的向量维数"
        return self.levels * self.features_per_level

    def get_config(self) -> dict:
        "获取编码器参数"
        return super().get_config() | {
            "levels": self.levels,
            "features_per_level": self.features_per_level,
            "base_resolution": self.base_resolution,
            "per_level_scale": self.per_level_scale,
            "log2_hashmap_size": self.log2_hashmap_size
        }
