"位置编码器"

import math
import torch
from torch import Tensor

from ctnerf.encoder.encoder import Encoder

class PositionEncoder(Encoder):
    "位置编码器, 使用 Fourier 频率编码"
    def __init__(self, dim, l=10):
        super().__init__("position", dim)
        self.l = l

    def embed(self, x: Tensor) -> Tensor:
        "位置编码, 使用频率编码"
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
