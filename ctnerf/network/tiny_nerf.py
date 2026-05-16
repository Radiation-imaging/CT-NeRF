"小型的 NeRF 神经网络"

from torch import Tensor
from torch import nn

from ctnerf.network.nerf import NeRF
from ctnerf.encoder.encoder import Encoder

class TinyNeRF(NeRF):
    "小型的 NeRF 神经网络"
    def __init__(self, encoder: Encoder, depth=2, width=64,
                 last_activation=nn.Softplus(beta=10)):
        super().__init__("tiny", encoder)
        self.depth = depth
        self.width = width
        input_dim = self.encoder.get_input_dim()
        # 网络结构
        layers = [
            nn.Linear(input_dim, width),
            nn.LeakyReLU(0.1),
            *[layer
              for _ in range(depth - 1)
              for layer in (nn.Linear(width, width), nn.LeakyReLU(0.1))
            ],
            nn.Linear(width, 1)
        ]
        if last_activation:
            layers.append(last_activation)
        self.net = nn.Sequential(*layers)
        # 初始化参数
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.1)
                nn.init.constant_(m.bias, 0.1)

    def forward(self, x:Tensor):
        "前向传播"
        x = self.encoder.embed(x)
        return self.net(x)

    def get_config(self):
        "获取模型参数"
        config = super().get_config()
        config["network"].update({
            "depth": self.depth,
            "width": self.width
        })
        return config
