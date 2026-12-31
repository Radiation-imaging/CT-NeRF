"编译 hashgrid_cuda"

import os
import sys

import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME

# CUDA 扩展源文件路径
CUDA_SOURCES = [
    "ctnerf/encoder/hashgrid_cuda/hashgrid.cpp",
    "ctnerf/encoder/hashgrid_cuda/hashgrid_kernel.cu",
]
# CUDA 扩展名称：完整包路径
CUDA_EXT_NAME = "ctnerf.encoder.hashgrid_cuda.hashgrid_cuda"

def _torch_cxx_standard():
    "探测扩展编译所需的 C++ 标准"
    header = os.path.join(os.path.dirname(torch.__file__),
                          "include", "torch", "csrc", "api", "include", "torch", "all.h")
    try:
        with open(header, encoding="utf-8") as f:
            content = f.read()
    except OSError:
        return "c++17"
    return "c++20" if "C++20 or later compatible compiler is required" in content else "c++17"


# 无 CUDA 编译环境时的提示 (仅在构建阶段输出)
SKIP_MESSAGES = [
    "=" * 68,
    "nvcc not found -- skipping the hashgrid_cuda extension build.",
    "The package will be installed without the CUDA-accelerated",
    "encoder. The pure PyTorch encoders are unaffected; select one",
    'of them via NeRFModel(..., encoder_name="hash") or',
    'encoder_name="fourier".',
    "To build the accelerated encoder, install a C++ toolchain and",
    "the CUDA toolkit, then reinstall this package.",
    "=" * 68,
]

# pip 安装时会在元数据准备与构建阶段各执行一次 setup.py,
# 通过当前命令名区分: 元数据阶段 (dist_info / egg_info) 不输出提示.
_METADATA_PASSES = {"dist_info", "egg_info"}


def _find_nvcc():
    "返回可用的 nvcc 路径, 无 CUDA 编译环境时返回 None."
    if not CUDA_HOME:
        return None
    nvcc = os.path.join(CUDA_HOME, "bin", "nvcc")
    return nvcc if os.path.isfile(nvcc) else None


def _emit(msg):
    "把构建提示直接写到终端, 绕过 pip 对构建输出的捕获; 无终端时回退到 stderr."
    try:
        with open("/dev/tty", "w", encoding="utf-8") as tty:
            print(msg, file=tty)
    except OSError:
        print(msg, file=sys.stderr)


def _announcing():
    "是否输出构建提示: 元数据准备阶段不输出, 避免同一安装重复两次."
    return not any(arg in _METADATA_PASSES for arg in sys.argv[1:])


NVCC = _find_nvcc()
ANNOUNCING = _announcing()
# 扩展编译标准需与 torch wheel 的构建标准一致
STD = _torch_cxx_standard()

if NVCC:
    if ANNOUNCING:
        _emit(f"Building the hashgrid_cuda extension (nvcc: {NVCC}, C++ standard: {STD}).")
    ext_modules = [
        CUDAExtension(
            name=CUDA_EXT_NAME,
            sources=CUDA_SOURCES,
            extra_compile_args={
                "cxx": ["-O3", f"-std={STD}"],
                "nvcc": ["-O3", "--use_fast_math", f"-std={STD}",
                         "-Xcompiler", "-fPIC"]
            }
        )
    ]
else:
    if ANNOUNCING:
        for line in SKIP_MESSAGES:
            _emit(line)
    ext_modules = []

# 需要预先通过 pyproject.toml 准备 Python 环境
setup(
    packages=find_packages(),
    include_package_data=True,
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension},
)
