"编译 hashgrid_cuda"

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="hashgrid_cuda",
    ext_modules=[
        CUDAExtension(
            name="hashgrid_cuda",
            sources=[
                "hashgrid.cpp",
                "hashgrid_kernel.cu",
            ],
            extra_compile_args={
                "cxx": [
                    "-O3",
                    "-std=c++17"
                ],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-std=c++17",
                    "-Xcompiler",
                    "-fPIC"
                ],
            },
        )
    ],
    cmdclass={
        "build_ext": BuildExtension
    }
)
