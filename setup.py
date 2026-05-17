"编译 hashgrid_cuda"

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# CUDA 扩展源文件路径
CUDA_SOURCES = [
    "ctnerf/encoder/hashgrid_cuda/hashgrid.cpp",
    "ctnerf/encoder/hashgrid_cuda/hashgrid_kernel.cu",
]
# CUDA 扩展名称：完整包路径
CUDA_EXT_NAME = "ctnerf.encoder.hashgrid_cuda.hashgrid_cuda"

setup(
    name="ctnerf",
    version="0.1.0",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "torch>=2.0.0",
        "numpy",
        "scipy"
    ],
    ext_modules=[
        CUDAExtension(
            name=CUDA_EXT_NAME,
            sources=CUDA_SOURCES,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17"],
                "nvcc": ["-O3", "--use_fast_math", "-std=c++17", "-Xcompiler", "-fPIC"]
            }
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
