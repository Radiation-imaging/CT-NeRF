"""
Hash Grid 位置编码器模块.

该模块实现基于 Hash Grid 的空间编码器, 使用多分辨率哈希表存储特征, 并通过插值计算坐标编码.

Classes
-------
HashGridEncoder
    使用 PyTorch 实现的基于 Hash Grid 的位置编码器
"""

from functools import reduce
import torch
from torch import nn
from torch import Tensor

from ctnerf.encoder.encoder import Encoder



class HashGridEncoder(Encoder, nn.Module):
    """
    Hash Grid 位置编码器.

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
        super().__init__("hash", dim)
        # 参数存储
        self.levels = levels
        self.features_per_level = features_per_level
        self.log2_hashmap_size = log2_hashmap_size
        self.hashmap_size = 2 ** log2_hashmap_size
        self.base_resolution = base_resolution
        self.per_level_scale = per_level_scale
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

    def _hash(self, coords: Tensor) -> Tensor:
        """
        计算坐标的 hash 值.

        Arguments
        ---------
            coords : Tensor, shape (N, dim)
                输入坐标

        Returns
        -------
            hashed : Tensor, shape (N, )
                坐标的 hash 值
        """
        vals = (coords.long() * self.primes).unbind(-1)
        hashed = reduce(torch.bitwise_xor, vals) % self.hashmap_size
        return hashed

    def embed(self, x: Tensor) -> Tensor:
        """
        把坐标映射为 hash 编码.

        Arguments
        ---------
            x : Tensor, shape (N, dim)
                输入的空间坐标

        Returns
        -------
            y : Tensor, shape (N, levels * features_per_level)
                编码后的特征向量
        """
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
