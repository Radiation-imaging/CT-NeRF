"2D 经典的 NeRF 神经网络"

import torch
from torch import Tensor
from torch import nn

from nerf.nerf_net import NeRF

class ClassicNeRF2D(NeRF):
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
