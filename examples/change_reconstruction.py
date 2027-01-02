"""
CT-NeRF 单次扫描变化重建示例

该示例参考 Imaging-System/demo/line_single_change.py, 演示在有先验的
情况下用单次直线型 CT 扫描 (下侧源排 -> 上侧探测器排) 重建物体的变化:

1. 在脚本内构建原始模体, 用 train_phantom 把模体信息载入 NeRF 作为先验;
2. 构建变化后的模体, 用 astra_toolbox 模拟单次直线扫描的投影数据;
3. 把新投影载入原模型继续训练 (refine 模式), 用先验正则化约束
   (tv / alpha / beta) 重建变化;
4. 与真实变化对比, 计算 MAE / RMSE / RelativeError 并展示图像.

整个示例不依赖外部数据文件, 所有数据均在脚本内生成.

Requirements
------------
- numpy
- matplotlib
- astra-toolbox
- ctnerf

Usage
-----
python change_reconstruction.py
python change_reconstruction.py -s 256 -d 512 -o output --no-show
"""

import argparse
import copy
import os

import astra
import numpy as np
from matplotlib import pyplot as plt

from ctnerf import NeRFModel



# 原始模体的形状定义, 使用归一化坐标 [0, 1] 表示
SHAPES_ORIGIN = [
    # 外边框
    {"type": "rectangle", "mu": 1.0, "xmin": 0.05, "xmax": 0.95,
     "ymin": 0.05, "ymax": 0.95},
    {"type": "rectangle", "mu": 0.0, "xmin": 0.10, "xmax": 0.90,
     "ymin": 0.10, "ymax": 0.90},
    # 左下角楔形条纹 (由浅到深)
    {"type": "rectangle", "mu": 0.2, "xmin": 0.20, "xmax": 0.40,
     "ymin": 0.20, "ymax": 0.23},
    {"type": "rectangle", "mu": 0.5, "xmin": 0.20, "xmax": 0.40,
     "ymin": 0.27, "ymax": 0.30},
    {"type": "rectangle", "mu": 0.8, "xmin": 0.20, "xmax": 0.40,
     "ymin": 0.34, "ymax": 0.37},
    # 右侧竖直条纹
    {"type": "rectangle", "mu": 0.3, "xmin": 0.62, "xmax": 0.65,
     "ymin": 0.55, "ymax": 0.80},
    {"type": "rectangle", "mu": 0.6, "xmin": 0.70, "xmax": 0.73,
     "ymin": 0.55, "ymax": 0.80},
    # 中央椭圆组
    {"type": "ellipse", "mu": 0.4, "cx": 0.35, "cy": 0.65,
     "rx": 0.10, "ry": 0.06, "angle": 30},
    {"type": "ellipse", "mu": 0.9, "cx": 0.60, "cy": 0.35,
     "rx": 0.05, "ry": 0.05},
    {"type": "ellipse", "mu": 0.2, "cx": 0.68, "cy": 0.68,
     "rx": 0.03, "ry": 0.03},
]

# 变化后模体的形状定义 (与原始模体的差异构成真实的变化)
SHAPES_NEW = [
    # 外边框 (不变)
    {"type": "rectangle", "mu": 1.0, "xmin": 0.05, "xmax": 0.95,
     "ymin": 0.05, "ymax": 0.95},
    {"type": "rectangle", "mu": 0.0, "xmin": 0.10, "xmax": 0.90,
     "ymin": 0.10, "ymax": 0.90},
    # 左下角楔形条纹: 最浅一条消失, 最深一条变浅
    {"type": "rectangle", "mu": 0.5, "xmin": 0.20, "xmax": 0.40,
     "ymin": 0.27, "ymax": 0.30},
    {"type": "rectangle", "mu": 0.6, "xmin": 0.20, "xmax": 0.40,
     "ymin": 0.34, "ymax": 0.37},
    # 右侧竖直条纹整体上移
    {"type": "rectangle", "mu": 0.3, "xmin": 0.62, "xmax": 0.65,
     "ymin": 0.60, "ymax": 0.85},
    {"type": "rectangle", "mu": 0.6, "xmin": 0.70, "xmax": 0.73,
     "ymin": 0.60, "ymax": 0.85},
    # 中央椭圆组: 旋转角反转, 小圆移动并缩小
    {"type": "ellipse", "mu": 0.4, "cx": 0.35, "cy": 0.65,
     "rx": 0.10, "ry": 0.06, "angle": -30},
    {"type": "ellipse", "mu": 0.9, "cx": 0.58, "cy": 0.38,
     "rx": 0.04, "ry": 0.04},
    # 新增的结构
    {"type": "ellipse", "mu": 0.7, "cx": 0.50, "cy": 0.50,
     "rx": 0.04, "ry": 0.04},
]


def build_phantom(shapes, vol_shape):
    """
    根据形状定义构建模体.

    坐标约定与 ctnerf 一致: 
    归一化坐标 [0, 1] 对应待重建区域 vol_region,
    像素中心位于 (i + 0.5) / n 处,
    即 phantom[i, j] 为 ((i + 0.5) / nx, (j + 0.5) / ny) 处的 mu 值.

    Arguments
    ---------
        shapes : list[dict]
            形状定义列表, 支持 rectangle (xmin, xmax, ymin, ymax)
            与 ellipse (cx, cy, rx, ry, angle)
        vol_shape : int | ndarray, shape (2,)
            模体分辨率

    Returns
    -------
        phantom : ndarray, shape vol_shape
            生成的模体
    """
    if np.isscalar(vol_shape):
        vol_shape = [vol_shape, vol_shape]
    nx, ny = vol_shape
    x = (np.arange(nx) + 0.5) / nx
    y = (np.arange(ny) + 0.5) / ny
    xx, yy = np.meshgrid(x, y, indexing="ij")
    phantom = np.zeros((nx, ny), dtype=float)
    for shape in shapes:
        stype = shape["type"]
        mu = shape.get("mu", 0.0)
        # 矩形
        if stype == "rectangle":
            mask = (
                (xx >= shape["xmin"]) & (xx <= shape["xmax"]) &
                (yy >= shape["ymin"]) & (yy <= shape["ymax"])
            )
        # (椭)圆
        elif stype == "ellipse":
            angle = np.deg2rad(shape.get("angle", 0.0))
            x_shift = xx - shape["cx"]
            y_shift = yy - shape["cy"]
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            x_rot = cos_a * x_shift + sin_a * y_shift
            y_rot = -sin_a * x_shift + cos_a * y_shift
            mask = (x_rot / shape["rx"]) ** 2 + (y_rot / shape["ry"]) ** 2 <= 1
        else:
            raise ValueError(f"Unknown shape type: {stype}")
        phantom[mask] = mu
    return phantom


def create_vol_geom(vol_shape, vol_region):
    """
    构建 astra 的体数据几何.

    Arguments
    ---------
        vol_shape : ndarray, shape (2,)
            模体分辨率, 按照 [nx, ny] 排布
        vol_region : ndarray, shape (2, 2)
            待重建物体所在矩形区域

    Returns
    -------
        vol_geom : dict
            astra 的体数据几何
    """
    if np.isscalar(vol_shape):
        vol_shape = [vol_shape, vol_shape]
    return astra.create_vol_geom(
        vol_shape[1], vol_shape[0],
        vol_region[0, 0], vol_region[0, 1],
        vol_region[1, 0], vol_region[1, 1],
    )


def linear_project(phantom, vol_region, src_num, src_length, src_distance,
                   det_num, det_length, det_distance):
    """
    使用 astra 模拟直线型单次扫描 (下侧源阵列 -> 上侧探测器阵列),
    每个源与每个探测器均连一条射线.

    astra 的 fanflat_vec 几何中, 每个源对应一个向量 (sx, sy, dx, dy, ux, uy),
    探测器 j 位于 (dx, dy) + (j - (det_num - 1) / 2) * (ux, uy) 处.
    其线积分数据按索引对应的是向量坐标经 y 翻转后的射线,
    因此 src_det_position 的 y 坐标与 astra 向量的 y 取反.

    Arguments
    ---------
        phantom : ndarray, shape vol_shape
            模体数据, [x, y] 布局
        vol_region : ndarray, shape (2, 2)
            待重建物体所在区域
        src_num : int
            射线源数目, 源在下侧沿 x 轴均匀排列
        src_length : float
            源排列长度
        src_distance : float
            源排到扫描中心的距离
        det_num : int
            探测器数目, 探测器在上侧沿 x 轴均匀排列
        det_length : float
            探测器排列长度
        det_distance : float
            探测器排到扫描中心的距离

    Returns
    -------
        projection : ndarray, shape (src_num * det_num, )
            模拟的投影数据
        src_det_position : ndarray, shape (src_num * det_num, 4)
            源与探测器的坐标, 按照 [sx, sy, dx, dy] 排布
    """
    vol_geom = create_vol_geom(phantom.shape, vol_region)
    # 源与探测器的均匀排列 (包含两端端点)
    p_src = np.linspace(-src_length / 2, src_length / 2, src_num)
    p_det = np.linspace(-det_length / 2, det_length / 2, det_num)
    # 向量构建: (sx, sy, dx, dy, ux, uy), u 为探测器步进方向
    vectors = np.zeros((src_num, 6))
    vectors[:, 0] = p_src
    vectors[:, 1] = -src_distance
    vectors[:, 3] = det_distance
    vectors[:, 4] = p_det[1] - p_det[0]
    proj_geom = astra.create_proj_geom("fanflat_vec", det_num, vectors)
    projector_id = astra.create_projector("line_fanflat", proj_geom, vol_geom)
    vol_id = astra.data2d.create("-vol", vol_geom, phantom.T)
    proj_id, projection = astra.create_sino(vol_id, projector_id)
    # 内存释放
    astra.data2d.delete(vol_id)
    astra.data2d.delete(proj_id)
    astra.projector.delete(projector_id)
    # 与投影数据对应的源与探测器坐标 (y 与 astra 向量相反)
    x_src, x_det = np.meshgrid(p_src, p_det, indexing="ij")
    src = np.stack([x_src.ravel(), np.full(x_src.size, src_distance)], axis=1)
    det = np.stack([x_det.ravel(), np.full(x_det.size, -det_distance)], axis=1)
    src_det_position = np.concatenate([src, det], axis=1)
    return projection.ravel(), src_det_position


def compute_metrics(pred, gt, eps=1e-8):
    "计算变化的 MAE / RMSE / Relative Error"
    pred = pred.reshape(-1)
    gt = gt.reshape(-1)
    diff = pred - gt
    mae = np.mean(np.abs(diff))
    rmse = np.sqrt(np.mean(diff ** 2))
    rel_error = np.linalg.norm(diff) / (np.linalg.norm(gt) + eps)
    print(f"MAE: {mae:.6e}")
    print(f"RMSE: {rmse:.6e}")
    print(f"RelativeError: {rel_error:.6e}")


def show_figs(figs, titles, layout=None, overrides=None, fig_path=None, show=True):
    """
    展示多幅 2D numpy 数组图像.

    Arguments
    ---------
        figs : list[ndarray]
            按显示方向 (已经转置好) 排布的 2D 数组列表
        titles : list[str]
            图像标题列表
        layout : tuple
            (rows, cols), 表示布局的行列数, 默认自动趋近于行列数相同的布局
        overrides : dict
            特定图像属性设置, 键为从 1 开始的编号,
            值可包含 cmap / vmin / vmax / xlabel / ylabel
        fig_path : str
            图片存储路径, 默认为 None, 表示不存储
        show : bool
            是否弹出图像窗口
    """
    n = len(figs)
    if layout is None:
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
    else:
        rows, cols = layout
    if overrides is None:
        overrides = {}
    plt.figure(figsize=(4.5 * cols, 3.8 * rows))
    for i, (fig, title) in enumerate(zip(figs, titles)):
        plot_id = i + 1
        ax = plt.subplot(rows, cols, plot_id)
        cfg = overrides.get(plot_id, {})
        im = ax.imshow(
            fig,
            cmap=cfg.get("cmap", "gray"),
            origin="upper",
            vmin=cfg.get("vmin"),
            vmax=cfg.get("vmax"),
        )
        ax.set_title(title)
        if cfg.get("xlabel"):
            ax.set_xlabel(cfg["xlabel"])
        if cfg.get("ylabel"):
            ax.set_ylabel(cfg["ylabel"])
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    if fig_path:
        plt.savefig(fig_path, dpi=150)
    if show:
        plt.show()
    plt.close()


def reconstruct_refine(model_origin, recon_origin, src_det_position,
                       projection, vol_region, recon_shape, train_args=None):
    "直接在原有的 NeRF 上接着训练"
    # 保留先验 NeRF 的副本用于正则化
    nerf_origin = copy.deepcopy(model_origin.nerf)
    model_origin.load_projection(src_det_position, projection, vol_region=vol_region)
    model_origin.train(
        args_path=train_args,
        nerf_origin=nerf_origin,
        tv=2e-6,
        alpha=1e-6,
        beta=1e-4,
    )
    recon_refine = model_origin.reconstruct(recon_shape=recon_shape)
    return recon_origin, recon_refine, recon_refine - recon_origin


def main(src_num=256, det_num=512, model="tiny", train_args=None, output=None, show=True):
    "使用默认参数, 在把模体信息载入 NeRF 的基础上进行变化重建"
    # 成像参数
    vol_shape = 256
    vol_region = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    src_length, src_distance = 10.0, 1.5
    det_length, det_distance = 10.0, 1.5

    # 构建原始模体, 并把模体信息载入 NeRF 作为先验
    print("构建原始模体并训练先验 NeRF...")
    phantom_origin = build_phantom(SHAPES_ORIGIN, vol_shape)
    model_origin = NeRFModel(dim=2, model_name=model, encoder_name="hash_cuda")
    model_origin.load_phantom(phantom_origin)
    model_origin.train_phantom(interpolation=True, epoch=1000)
    recon_origin = model_origin.reconstruct(recon_shape=vol_shape)

    # 构建变化后模体, 并模拟单次直线扫描的投影
    print("构建变化后模体并模拟单次直线扫描...")
    phantom_new = build_phantom(SHAPES_NEW, vol_shape)
    truth_delta = phantom_new - phantom_origin
    projection, src_det_position = linear_project(
        phantom_new, vol_region,
        src_num, src_length, src_distance,
        det_num, det_length, det_distance
    )

    # 在先验的基础上重建变化
    print("使用 refine 模式重建变化...")
    _, recon_new, delta = reconstruct_refine(
        model_origin, recon_origin, src_det_position,
        projection, vol_region, vol_shape, train_args
    )

    # 结果评估
    compute_metrics(delta, truth_delta)

    # 结果展示与保存
    vmax = max(np.abs(truth_delta).max(), np.abs(delta).max())
    fig_path = None
    if output is not None:
        os.makedirs(output, exist_ok=True)
        fig_path = f"{output}/change_reconstruction.png"
        np.savez(
            f"{output}/change_reconstruction.npz",
            truth_origin=phantom_origin,
            truth_new=phantom_new,
            truth_delta=truth_delta,
            recon_origin=recon_origin,
            recon_new=recon_new,
            delta=delta,
        )
    show_figs(
        figs=[
            phantom_origin.T, phantom_new.T, truth_delta.T,
            recon_origin.T, recon_new.T, delta.T
        ],
        titles=[
            "Truth Origin", "Truth New", "Truth Delta",
            "Recon Origin", "Recon New", "Delta"
        ],
        layout=(2, 3),
        overrides={
            3: {"cmap": "bwr", "vmin": -vmax, "vmax": vmax},
            6: {"cmap": "bwr", "vmin": -vmax, "vmax": vmax},
        },
        fig_path=fig_path,
        show=show,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CT-NeRF 单次扫描变化重建示例")
    parser.add_argument("-s", "--src-num", type=int, default=256,
                        help="射线源数目 (默认 256)")
    parser.add_argument("-d", "--det-num", type=int, default=512,
                        help="探测器数目 (默认 512)")
    parser.add_argument("-m", "--model", type=str, default="tiny",
                        choices=["tiny", "tcnn"],
                        help="网络后端 (默认 tiny)")
    parser.add_argument("-t", "--train-args", type=str, default=None,
                        help="训练参数 CSV 文件路径, 默认使用内置默认值")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="结果输出目录, 默认不保存")
    parser.add_argument("--no-show", action="store_true",
                        help="不弹出图像窗口")
    args = parser.parse_args()
    main(
        src_num=args.src_num,
        det_num=args.det_num,
        model=args.model,
        train_args=args.train_args,
        output=args.output,
        show=not args.no_show,
    )
