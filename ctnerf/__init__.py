"""
CT-NeRF 包入口模块

该模块提供 CT-NeRF 软件包的主要接口, 包含用于 CT 图像重建的 NeRFModel 类.

Classes
-------
NeRFModel
    NeRF 模型封装类, 提供模型训练与图像重建等功能
"""

from .nerf import NeRFModel

__all__ = ["NeRFModel"]
