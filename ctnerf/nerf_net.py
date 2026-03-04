"NeRF 神经网络结构"

from abc import ABC, abstractmethod
import math
import torch
from torch import Tensor
from torch import nn

class NeRF(nn.Module, ABC):
    "2D Fourier NeRF 神经网络"

    def embed(self, x:Tensor) -> Tensor:
        "位置编码, 使用频率编码"
        freqs = 2 ** torch.arange(self.l, device=x.device) * math.pi
        x_exp = x[:, None, :] * freqs[:, None]
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        return torch.cat([x, sin.view(x.size(0), -1), cos.view(x.size(0), -1)], dim=-1)

    @abstractmethod
    def get_config(self) -> dict:
        "获取模型参数"
