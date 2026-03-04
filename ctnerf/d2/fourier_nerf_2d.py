"2D Fourier NeRF 神经网络"

from torch import Tensor
from torch import nn

from nerf.nerf_net import NeRF

class FourierNeRF2D(NeRF):
    "2D Fourier NeRF 神经网络"
    def __init__(self, l=8, hidden=256):
        super().__init__()
        self.l = l
        self.hidden = hidden
        in_dim = 2 + 4 * l
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x:Tensor):
        "前向传播"
        x = self.embed(x)
        return nn.functional.relu(self.net(x))  # 保证非负密度

    def get_config(self):
        "获取模型参数"
        return {
            "depth": sum(1 for layer in self.net if isinstance(layer, nn.Linear)),
            "width": self.hidden,
            "L": self.l,
        }
