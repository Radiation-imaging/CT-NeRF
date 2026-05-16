"经典的 NeRF 神经网络"

import torch
from torch import Tensor
from torch import nn

from ctnerf.network.nerf import NeRF
from ctnerf.encoder.encoder import Encoder

class ClassicNeRF(NeRF):
    "经典的 NeRF 神经网络"
    def __init__(self, encoder: Encoder, depth=8, skips=[4], width=128):
        super().__init__("classic", encoder)
        self.depth = depth
        self.width = width
        self.skips = skips
        input_dim = self.encoder.get_input_dim()
        self.linears = nn.ModuleList(
            [nn.Linear(input_dim, width)] +
            [nn.Linear(width, width) if i not in skips else nn.Linear(width + input_dim, width)
             for i in range(depth-1)])
        self.output_linear = nn.Linear(width, 1)

    def forward(self, x:Tensor):
        "前向传播"
        inputs = self.encoder.embed(x)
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
        config = super().get_config()
        config["network"].update({
            "depth": self.depth,
            "width": self.width,
            "skips": self.skips
        })
        return config
