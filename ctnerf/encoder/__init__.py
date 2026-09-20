"""
编码器模块.

该模块提供多种空间编码方案, 用于将空间坐标映射到高维特征空间.

Classes
-------
Encoder
    编码器抽象基类
FourierEncoder
    基于 Fourier 频率的位置编码器
HashGridEncoder
    基于 Hash Grid 的空间编码器 (PyTorch 实现)
HashGridEncoderCUDA
    基于 Hash Grid 的空间编码器 (CUDA 核实现, 导入失败回退 PyTorch 版本)
"""

import warnings

from .encoder import Encoder
from .fourier_encoder import FourierEncoder
from .hashgrid_encoder import HashGridEncoder

try:
    # 使用 CUDA kernel 完成的 HashGrid 编码器
    from .hashgrid_encoder_cuda import HashGridEncoderCUDA
except ImportError as e:
    # 使用 PyTorch 完成的 HashGrid 编码器
    warnings.warn(f"hashgrid_cuda not available: {e}\nfalling back to PyTorch version")
    HashGridEncoderCUDA = HashGridEncoder

__all__ = ["Encoder", "FourierEncoder", "HashGridEncoder", "HashGridEncoderCUDA"]
