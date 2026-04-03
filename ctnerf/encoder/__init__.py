"编码器"

import warnings

from .encoder import Encoder
from .position_encoder import PositionEncoder
from .hash_encoder import HashGridEncoder

try:
    # 使用 CUDA kernel 完成的 HashGrid 编码器
    from .hashgrid_encoder_cuda import HashGridEncoderCUDA
except ImportError as e:
    # 使用 PyTorch 完成的 HashGrid 编码器
    warnings.warn(f"hashgrid_cuda not available: {e}\nfalling back to PyTorch version")
    HashGridEncoderCUDA = HashGridEncoder

__all__ = ["Encoder", "PositionEncoder", "HashGridEncoder", "HashGridEncoderCUDA"]
