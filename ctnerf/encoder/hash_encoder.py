"Hash Grid 位置编码器"

from functools import reduce
import torch
from torch import nn
from torch import Tensor

from nerf.encoder.encoder import Encoder


class HashGridEncoder(Encoder, nn.Module):
    "Hash Grid 位置编码器"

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
        self.hash_tables = nn.ParameterList([
            nn.Parameter(
                torch.randn(self.hashmap_size, features_per_level) * 1e-4
            )
            for _ in range(levels)
        ])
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

    def _hash(self, coords: Tensor) -> Tensor:
        "计算坐标的 hash 值"
        vals = (coords.long() * self.primes).unbind(-1)
        hashed = reduce(torch.bitwise_xor, vals) % self.hashmap_size
        return hashed

    def embed(self, x: Tensor) -> Tensor:
        "把坐标映射为 hash 编码"
        # 坐标归一化
        x = self._normalize(x)
        # 结果记录
        outputs = []
        offsets = self.offsets.to(x.device)
        # 逐层计算 hash 编码
        for level in range(self.levels):
            # 该层分辨率
            resolution = int(self.base_resolution * (self.per_level_scale ** level))
            # 计算所在体素的顶点坐标
            pos = x * resolution
            voxel = torch.floor(pos).int()
            frac = pos - voxel.float()
            vertices = voxel[:, None, :] + offsets[None, :, :]
            # 计算所在体素顶点位置的 hash 值
            idx = self._hash(vertices.reshape(-1, self.dim)).view(-1, self.n_vertices)
            table = self.hash_tables[level]
            feats = table[idx]
            # 构造插值权重
            weights = None
            if self.dim == 2:
                wx = frac[:,0]
                wy = frac[:,1]
                weights = torch.stack([
                    (1-wx)*(1-wy),
                    (1-wx)*(wy),
                    (wx)*(1-wy),
                    (wx)*(wy)
                ], dim=-1)
            elif self.dim == 3:
                wx = frac[:,0]
                wy = frac[:,1]
                wz = frac[:,2]
                weights = torch.stack([
                    (1-wx)*(1-wy)*(1-wz),
                    (1-wx)*(1-wy)*(wz),
                    (1-wx)*(wy)*(1-wz),
                    (1-wx)*(wy)*(wz),
                    (wx)*(1-wy)*(1-wz),
                    (wx)*(1-wy)*(wz),
                    (wx)*(wy)*(1-wz),
                    (wx)*(wy)*(wz)
                ], dim=-1)
            # 使用插值计算坐标的 hash 编码
            feat = torch.sum(feats * weights[..., None], dim=1)
            outputs.append(feat)
        return torch.cat(outputs, dim=-1)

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
