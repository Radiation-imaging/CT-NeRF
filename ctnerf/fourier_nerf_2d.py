"2D Fourier NeRF 神经网络"

import math
import torch
from torch import Tensor
from torch import nn

class FourierNeRF2D(nn.Module):
    "2D Fourier NeRF 神经网络"
    def __init__(self, l=8, hidden=256):
        super().__init__()
        self.l = l
        in_dim = 2 + 4 * l
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def embed(self, x:Tensor) -> Tensor:
        "映射"
        freqs = 2 ** torch.arange(self.l, device=x.device) * math.pi
        x_exp = x[:, None, :] * freqs[:, None]
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        return torch.cat([x, sin.view(x.size(0), -1), cos.view(x.size(0), -1)], dim=-1)

    def forward(self, x:Tensor):
        "前向传播"
        x = self.embed(x)
        return nn.functional.relu(self.net(x))  # 保证非负密度
