"小型的 NeRF 神经网络"

from torch import Tensor
from torch import nn

from nerf.network.nerf import NeRF
from nerf.encoder.encoder import Encoder

class TinyNeRF(NeRF):
    "小型的 NeRF 神经网络"
    def __init__(self, encoder: Encoder, depth=2, width=64):
        super().__init__(encoder)
        self.depth = depth
        self.width = width
        input_dim = self.encoder.get_input_dim()
        self.net = nn.Sequential(
            nn.Linear(input_dim, width),
            nn.ReLU(),
            *[layer
              for _ in range(depth - 1)
              for layer in (nn.Linear(width, width), nn.ReLU())
            ],
            nn.Linear(width, 1)
        )

    def forward(self, x:Tensor):
        "前向传播"
        x = self.encoder.embed(x)
        return nn.functional.relu(self.net(x))  # 保证非负密度

    def get_config(self):
        "获取模型参数"
        return self.encoder.get_config() | {
            "depth": self.depth,
            "width": self.width
        }
