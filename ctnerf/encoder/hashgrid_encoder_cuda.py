"使用 CUDA 实现的 Hash Grid 编码器"

import torch
from torch import nn, Tensor

from nerf.encoder.encoder import Encoder

from nerf.encoder.hashgrid_cuda import hashgrid_cuda


class HashGridFunction(torch.autograd.Function):
    "Hash Table 用于前向传播与反向传播的辅助类"
    @staticmethod
    def forward(ctx, x, table, offsets, primes,
                dim, levels, hashmap_size,
                feat_per_level,
                base_resolution, per_level_scale):
        out = hashgrid_cuda.forward(
            x, table, offsets, primes,
            dim, levels, hashmap_size,
            feat_per_level,
            base_resolution, per_level_scale
        )
        ctx.save_for_backward(x, offsets, primes)
        ctx.params = (
            dim, levels, hashmap_size,
            feat_per_level,
            base_resolution, per_level_scale
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, offsets, primes = ctx.saved_tensors
        dim, levels, hashmap_size, feat_per_level, \
        base_resolution, per_level_scale = ctx.params
        grad_table = hashgrid_cuda.backward(
            x, grad_out.contiguous(),
            offsets, primes,
            dim, levels, hashmap_size,
            feat_per_level,
            base_resolution, per_level_scale
        )
        return (
            None,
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
    "使用 CUDA 实现的 Hash Grid 编码器"
    def __init__(
        self,
        dim,
        levels = 16,
        features_per_level = 2,
        log2_hashmap_size = 16,
        base_resolution = 16,
        per_level_scale = 1.5,
        bound_min = -1.0,
        bound_max = 1.0
    ):
        super().__init__(dim)
        # 参数存储
        self.levels = levels
        self.features_per_level = features_per_level
        self.hashmap_size = 2 ** log2_hashmap_size
        self.base_resolution = base_resolution
        self.per_level_scale = per_level_scale
        # 坐标范围
        self.bound_min = bound_min
        self.bound_max = bound_max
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

    def _normalize(self, x: Tensor) -> Tensor:
        "将输入坐标归一化到 [0,1]"
        if isinstance(self.bound_min, float):
            x = (x - self.bound_min) / (self.bound_max - self.bound_min)
        elif isinstance(self.bound_min, (list, tuple, Tensor)):
            bound_min = torch.as_tensor(
                self.bound_min, dtype=x.dtype, device=x.device
            )
            bound_max = torch.as_tensor(
                self.bound_max, dtype=x.dtype, device=x.device
            )
            if bound_min.shape != bound_max.shape:
                raise ValueError("bound_min and bound_max must have same shape")
            if bound_min.numel() != x.shape[-1]:
                raise ValueError(
                    f"dimension mismatch: bound has {bound_min.numel()} dims "
                    f"but x has {x.shape[-1]}"
                )
            x = (x - bound_min) / (bound_max - bound_min)
        else:
            raise TypeError(
                f"the types of bound_min ({type(self.bound_min)}) and "
                f"bound_max ({self.bound_max}) are not supported"
            )
        return torch.clamp(x, 0.0, 1.0)

    def embed(self, x: Tensor) -> Tensor:
        "把坐标映射为 hash 编码"
        x = self._normalize(x)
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
        return self.levels * self.features_per_level

    def get_config(self) -> dict:
        return {
            "levels": self.levels,
            "features_per_level": self.features_per_level,
            "base_resolution": self.base_resolution,
            "per_level_scale": self.per_level_scale,
            "hashmap_size": self.hashmap_size,
            "bound_min": self.bound_min,
            "bound_max": self.bound_max
        }
