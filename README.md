# CT-NeRF

这是一个使用 NeRF 进行 CT 重建的 Python 包.

CT-NeRF 把待重建物体的线衰减系数 $\mu(x)$ 表示为一个连续的神经表征, 直接结合射线源与探测器的位置, 使用 CT 投影数据训练, 从而完成图像重建; 也支持把已知模体或历史扫描载入为先验, 在此基础上重建物体的变化.

## 安装

要求 Python >= 3.12.

### 从 PyPI 安装

```bash
pip install ctnerf              # 仅安装包本体
pip install "ctnerf[examples]"  # 或连同示例所需依赖一并安装
```

安装过程会自动构建: 机器上有 nvcc 时编译 CUDA 加速的 `hash_cuda` 编码器, 没有则自动跳过, 使用纯 PyTorch 实现的 `hash` / `fourier` 编码器, 功能不受影响.

### 从源码安装

可以使用如下命令拉取此仓库并在本地安装 CT-NeRF 的 Python 包:

```bash
git clone git@github.com:Radiation-imaging/CT-NeRF.git
cd CT-NeRF
pip install .
```

常用的安装参数:
- `-e`: 可编辑安装, 源码修改即时生效, 适合开发, 即 `pip install -e .`;
- `".[examples]"`: 连同示例所需依赖 (astra-toolbox 等) 一并安装, 即 `pip install ".[examples]"`;
- `--no-build-isolation`: 默认的构建隔离会在隔离环境中重新下载一份 torch 用于编译扩展, 若环境中已安装 torch, 追加此参数可避免重复下载;
- 需要多次安装时, 可先用 `pip wheel . --no-deps -w dist` 构建 wheel, 之后 `pip install dist/ctnerf-*.whl`, 避免每次重新编译扩展.

为了使用 `hash_cuda` 编码器, 还需要配置 C++ / CUDA 编译环境 (编译脚本目前仅支持 Linux):

```bash
sudo apt install build-essential
sudo apt install nvidia-cuda-toolkit
```

无 CUDA 环境时, 可改用纯 PyTorch 实现的 `hash` 或 `fourier` 编码器 (见 `NeRFModel` 的 `encoder_name` 参数), 无需编译 C++ / CUDA 扩展.

### tcnn 网络后端 (可选)

可选的 `tcnn` 网络后端使用 [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) 把 hash 编码与 MLP 融合进单个 CUDA kernel (Tensor Core + FP16), 能实现更快的训练, 但需要单独安装其 PyTorch 绑定, 安装方式如下:

```bash
pip install --no-build-isolation "git+ssh://git@github.com/NVlabs/tiny-cuda-nn.git@2e757bb#subdirectory=bindings/torch"
```

#### 常见安装问题

- 若编译报 `C++20 or later compatible compiler is required`: Python 3.13 起的 torch wheel 以 C++20 构建, 而绑定默认以 `-std=c++17` 编译. 本地克隆 tcnn 后, 将 `bindings/torch/setup.py` 中的 `base_cflags` 改为 `["-std=c++20"]` (仅需升 g++ 侧, nvcc 侧维持不变), 再从本地安装; 或改用 Python 3.12 环境 (其 torch wheel 为 C++17 构建).
- 若 nvcc 报宿主编译器版本不受支持: 出现原因是系统 g++/gcc 超出该 CUDA 版本 nvcc 的上限, 可以安装一个受支持的旧版编译器, 并以 `CXX=g++-12 CC=gcc-12` 前缀安装命令指定.

通过如下方式可拉取仓库后安装:

```bash
git clone --filter=blob:none ssh://git@github.com/NVlabs/tiny-cuda-nn.git
cd tiny-cuda-nn
git checkout 2e757bb
git submodule update --init --recursive --depth 1
cd bindings/torch
pip install --no-build-isolation .
```

该后端默认启用 tcnn 的 JIT 融合, 需要环境中 `nvidia-cuda-nvrtc-cu12` 版本不超过显卡驱动支持的 CUDA 版本, 若环境不满足, 后端会自动回退到常规路径. 可用 `model_kwargs={"jit_fusion": False}` 显式关闭.

## 示例代码

在 [`examples/`](./examples/) 目录下, 包含有示例代码脚本, 不需要额外下载数据, 可以直接运行.

注意 `examples/` 不随 `pip install` 安装, 从 PyPI 安装的用户可通过项目页面的 Download files 下载源码包并解压获取示例, 或直接克隆仓库.

下述示例均支持 `-o output` 保存结果 (`.png` / `.npz`), `--no-show` 关闭 `plt.show` 弹窗, 使用 `-h` 查看全部参数, 使用 `-m` 选择网络后端 (`tiny` 默认 / `tcnn`).

### 平行束扫描重建

```bash
python examples/basic_reconstruction.py
```

使用平行束 CT 扫描的结果进行图像重建:

1. 使用 ASTRA Toolbox 生成 Shepp-Logan 模体;
2. 使用 ASTRA Toolbox 模拟 180 度范围平行束扫描的投影数据;
3. 将投影数据载入 NeRF, 进行训练与图像重建;
4. 与真实图对比, 计算 MSE / PSNR / SSIM, 并展示结果对比图.

### 锥束扫描重建

```bash
python examples/cone_reconstruction.py
```

使用三维锥束 CT 扫描的结果进行体数据重建:

1. 使用 ASTRA Toolbox 生成三维 Shepp-Logan 模体;
2. 使用 ASTRA Toolbox 模拟锥束扫描的投影数据;
3. 将投影数据载入 NeRF, 进行训练与体数据重建, 并与 ASTRA 的 FDK 重建对比;
4. 与真实图对比, 计算 MSE / PSNR / SSIM, 并展示三个方向的中间切片对比图.

### 单次扫描变化重建

```bash
python examples/change_reconstruction.py
```

使用直线型 CT 进行单次扫描变化重建:

1. 脚本内构建原始模体, 并把模体信息载入 NeRF 作为先验;
2. 构建变化后的模体, 使用 ASTRA Toolbox 模拟单次直线扫描;
3. 把新投影载入原模型继续训练, 用先验正则化约束重建变化;
4. 与真实变化对比, 计算 MAE / RMSE / RelativeError, 并展示结果对比图.

## 使用说明

### API 概览

入口为 `ctnerf.NeRFModel`:

```python
from ctnerf import NeRFModel

model = NeRFModel(
    dim=2,                     # 维度
    model_name="tiny",         # 网络结构: "classic" | "tiny" | "tcnn"
    encoder_name="hash_cuda",  # 编码器: "fourier" | "hash" | "hash_cuda"
    model_path=None,           # 模型权重的载入路径
    model_kwargs=None,         # 网络参数
    encoder_kwargs=None        # 编码器参数
)
```

该类的方法有 (下表中只包含方法名, 不包含签名):

| 方法 | 说明 |
|---|---|
| `load_phantom()` | 载入体模数据 (配合 `train_phantom`) |
| `load_projection()` | 载入射线源与探测器坐标和投影数据 (-log 数据) |
| `train_phantom()` | 把体模信息载入 NeRF 网络 |
| `train()` | 由投影数据训练 NeRF 网络 |
| `train_delta()` | 训练与先验模型的差异图 |
| `compute_ray_loss()` | 计算每条射线的投影残差 |
| `reconstruct()` | 以给定分辨率重建图像 |
| `save_config()` | 保存模型结构与训练过程信息 (HDF5) |

### 坐标与数据约定

- **图像布局**: 数组维度按 `[x, y]` (2D) 或 `[x, y, z]` (3D) 排布, `phantom[i, j]` / `phantom[i, j, k]` 为划分网格中心处的 $\mu$ 值, 整个网格即图像所在区域的实际大小由 `vol_region` 给定.
- **射线坐标**: `src_det_position` 每行为一条射线的源与探测器坐标 (真实坐标), 共 `2 * dim` 列, 2D 按 `[sx, sy, dx, dy]` 排布, 3D 按 `[sx, sy, sz, dx, dy, dz]` 排布; 每行与 `projection` 的一个元素对应, `projection` 为 $\mu$ 沿射线的线积分 (-log 数据).
- **自动截断与归一化**: `load_projection` 会自动把射线截断到 `vol_region` 边界, 剔除与区域不相交的射线, 并把投影数据除以相交弦长, 因此训练目标为 $\mu$ 沿射线的均值, 与射线源 / 探测器的具体位置无关.
- **与 ASTRA Toolbox 配合**: 若使用 ASTRA Toolbox 生成模拟投影, 需保证 src_det_position 与 astra 数据按索引一一对应, 包括探测器排布与 y 方向约定, 具体做法见示例脚本的实现与注释 (示例为 2D 情形, 3D 同理).

### 训练参数配置

`train` / `train_delta` 的训练调度由 CSV 文件配置 (使用 `args_path` 传入参数文件路径, 缺省时使用内置默认值), 各列含义:

| 列 | 含义 |
|---|---|
| `epoch` | 总训练轮数 (仅首行) |
| `phase_edge` | 阶段终点 (占总轮数比例, 首行为 0, 末行必须为 1.0) |
| `lr` | 该阶段起点的学习率 (阶段内指数衰减) |
| `ray_batch` | 每轮采样的射线数 |
| `num_sample` | 每条射线的采样点数 |
| `hard_ratio` | 大 loss 射线的重点采样比例 |
| `ema_decay` | 射线 loss 的 EMA 衰减系数 |
| `gamma` | 重点采样概率的幂指数 |

在 [`examples/train_args/`](./examples/train_args/) 目录下有参数文件示例.

## 项目结构

```
CT-NeRF/
├── ctnerf/                           # CT-NeRF 包
│   ├── __init__.py                   # 包入口, 导出 NeRFModel
│   ├── nerf.py                       # NeRFModel
│   ├── encoder/                      # 编码器
│   │   ├── encoder.py                #   编码器抽象基类
│   │   ├── fourier_encoder.py        #   Fourier 频率编码 (纯 PyTorch)
│   │   ├── hashgrid_encoder.py       #   多分辨率哈希编码 (纯 PyTorch)
│   │   ├── hashgrid_encoder_cuda.py  #   哈希编码的 CUDA 封装 (调用下方扩展)
│   │   └── hashgrid_cuda/            #   CUDA 扩展源码 (C++ / CUDA, 由 setup.py 编译)
│   ├── network/                      # NeRF 网络结构
│   │   ├── nerf.py                   #   网络抽象基类
│   │   ├── tiny_nerf.py              #   轻量 MLP (默认)
│   │   ├── tcnn_nerf.py              #   tiny-cuda-nn 融合后端
│   │   └── classic_nerf.py           #   经典 NeRF 结构 (带 skip connection)
│   └── utils/
│       ├── train_config.py           #   分阶段训练参数配置 (CSV 读取与训练调度)
│       ├── regularizers.py           #   TV 正则化辅助函数
│       └── finite_diff.py            #   有限差分算子 (供正则化计算梯度)
├── examples/
│   ├── basic_reconstruction.py       # 平行束扫描重建示例
│   ├── cone_reconstruction.py        # 三维锥束扫描重建示例
│   ├── change_reconstruction.py      # 单次扫描变化重建示例
│   └── train_args/                   # 训练参数 CSV 示例
├── .github/workflows/build.yml       # 构建与 PyPI 发布流水线
├── pyproject.toml                    # 包元数据与依赖
├── setup.py                          # CUDA 扩展的编译脚本
├── MANIFEST.in                       # sdist 附带文件的清单
├── requirements.txt                  # 验证过的完整环境
├── LICENSE                           # MIT 许可证
└── README.md
```

## 许可

本项目基于 [MIT License](./LICENSE) 发布.
