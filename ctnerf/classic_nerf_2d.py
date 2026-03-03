"2D 经典的 NeRF 神经网络"

import math
import torch
from torch import Tensor
from torch import nn

class ClassicNeRF2D(nn.Module):
    "2D Fourier NeRF 神经网络"
    def __init__(self, depth=8, skips=[4], width=128, l=10):
        super().__init__()
        self.depth = depth
        self.width = width
        self.l = l
        self.skips = skips
        input_dim = 2 * (2 * l + 1)
        self.linears = nn.ModuleList(
            [nn.Linear(input_dim, width)] +
            [nn.Linear(width, width) if i not in skips else nn.Linear(width + input_dim, width)
             for i in range(depth-1)])
        self.output_linear = nn.Linear(width, 1)

    def embed(self, x:Tensor) -> Tensor:
        "位置编码"
        freqs = 2 ** torch.arange(self.l, device=x.device) * math.pi
        x_exp = x[:, None, :] * freqs[:, None]
        sin = torch.sin(x_exp)
        cos = torch.cos(x_exp)
        return torch.cat([x, sin.view(x.size(0), -1), cos.view(x.size(0), -1)], dim=-1)

    def forward(self, x:Tensor):
        "前向传播"
        inputs = self.embed(x)
        x = inputs
        for i in range(self.depth):
            x = self.linears[i](x)
            x = nn.functional.relu(x)
            if i in self.skips:
                x = torch.cat([inputs, x], -1)
        outputs = self.output_linear(x)
        return nn.functional.relu(outputs)

    def get_config(self):
        "获取模型参数"
        return {
            "depth": self.depth,
            "width": self.width,
            "L": self.l,
            "skips": self.skips
        }
