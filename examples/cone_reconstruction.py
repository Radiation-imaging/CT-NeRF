"""
CT-NeRF 三维锥束扫描重建示例

该示例演示如何使用 CT-NeRF 完成一次锥束 CT 扫描的图像重建:
使用 ASTRA Toolbox 生成 Shepp-Logan 模体并模拟锥束扫描的投影数据,
再使用 NeRFModel 载入投影数据进行训练与重建,
最后与模体对比, 计算 MSE / PSNR / SSIM 并展示图像.

整个示例不依赖外部数据文件, 所有数据均在脚本内生成.

Requirements
------------
- numpy
- matplotlib
- astra-toolbox
- scikit-image
- ctnerf

Usage
-----
python cone_reconstruction.py
python cone_reconstruction.py -a 120 -d 128 -o output --no-show
"""

import argparse
import os

import astra
import numpy as np
from matplotlib import pyplot as plt
from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity,
)

from ctnerf import NeRFModel



def create_vol_geom(vol_shape, vol_region):
    """
    构建 astra 的体数据几何.

    Arguments
    ---------
        vol_shape : ndarray, shape (3,)
            模体分辨率, 按照 [nx, ny, nz] 排布
        vol_region : ndarray, shape (3, 2)
            待重建物体所在区域

    Returns
    -------
        vol_geom : dict
            astra 的体数据几何
    """
    # 若为标量则表示 3 个维度分辨率相同
    if np.isscalar(vol_shape):
        vol_shape = [vol_shape] * 3
    return astra.create_vol_geom(
        *np.asarray(vol_shape)[[1, 0, 2]],
        *np.asarray(vol_region)[[1, 0, 2], :].ravel()
    )


def shepp_logan_phantom_3d(vol_shape, vol_region):
    """
    使用 astra 生成 3 维 Shepp-Logan 模体.

    Arguments
    ---------
        vol_shape : ndarray, shape (3,)
            模体分辨率, 按照 [nx, ny, nz] 排布
        vol_region : ndarray, shape (3, 2)
            待重建物体所在区域

    Returns
    -------
        phantom : ndarray, shape vol_shape
            生成的模体, 按照 [x, y, z] 布局
    """
    vol_geom = create_vol_geom(vol_shape, vol_region)
    phantom_id, phantom = astra.data3d.shepp_logan(vol_geom)
    astra.data3d.delete(phantom_id)
    return phantom.transpose(2, 1, 0)


def cone_project(phantom, vol_region, ang_num, det_num, det_length,
                 src_distance=4.0, det_distance=4.0):
    """
    使用 astra 模拟三维锥束扫描, 返回投影数据与对应的源和探测器坐标.

    astra 的约定:
    角度 theta 时源与探测器中心分别位于旋转中心两侧的 (-sin theta, cos theta) 方向上,
    距离分别为 src_distance 与 det_distance;
    探测器为 det_num x det_num 平面, 行序沿 z 轴, 列序沿 (cos theta, sin theta) 方向,
    行列像素中心位于 (i + 0.5) * d_det - det_length / 2 处;
    本函数按同一约定生成 src_det_position, 保证射线与投影一一对应.

    Arguments
    ---------
        phantom : ndarray, shape (nx, ny, nz)
            模体数据, [x, y, z] 布局
        vol_region : ndarray, shape (3, 2)
            待重建物体所在区域
        ang_num : int
            投影角度数, 角度在 [0, 2pi) 内均匀分布
        det_num : int
            探测器行 / 列数目
        det_length : float
            探测器边长
        src_distance : float
            源到旋转中心的距离
        det_distance : float
            探测器到旋转中心的距离

    Returns
    -------
        projection : ndarray, shape (det_num, ang_num, det_num)
            模拟的投影数据
        src_det_position : ndarray, shape (ang_num * det_num * det_num, 6)
            源与探测器的坐标, 按照 [sx, sy, sz, dx, dy, dz] 排布
    """
    theta = np.linspace(0, 2 * np.pi, ang_num, endpoint=False)
    d_det = det_length / det_num
    # astra 投影
    vol_geom = create_vol_geom(phantom.shape, vol_region)
    proj_geom = astra.create_proj_geom(
        "cone", d_det, d_det, det_num, det_num, theta,
        src_distance, det_distance
    )
    vol_id = astra.data3d.create("-vol", vol_geom, phantom.transpose(2, 1, 0))
    proj_id, projection = astra.create_sino3d_gpu(vol_id, proj_geom, vol_geom)
    # 内存释放
    astra.data3d.delete(vol_id)
    astra.data3d.delete(proj_id)
    # 生成源与探测器坐标
    p_det = np.linspace(-det_length / 2 + d_det / 2, det_length / 2 - d_det / 2, det_num)
    v_det_mg, theta_mg, u_det_mg = np.meshgrid(
        p_det, theta + np.pi / 2, p_det[::-1], indexing="ij"
    )
    cos_theta = np.cos(theta_mg)
    sin_theta = np.sin(theta_mg)
    x_src = -src_distance * cos_theta
    y_src = -src_distance * sin_theta
    z_src = np.zeros_like(x_src)
    x_det = det_distance * cos_theta - sin_theta * u_det_mg
    y_det = det_distance * sin_theta + cos_theta * u_det_mg
    z_det = np.zeros_like(x_det) + v_det_mg
    # 组装源与探测器坐标
    src_det_position = np.stack([
        x_src.ravel(), y_src.ravel(), z_src.ravel(),
        x_det.ravel(), y_det.ravel(), z_det.ravel()
    ], axis=1)
    return projection, src_det_position


def fdk_reconstruct(projection, vol_shape, vol_region, ang_num, det_num,
                    det_length, src_distance=4.0, det_distance=4.0):
    """
    使用 astra 的 FDK 算法做参考重建.

    Returns
    -------
        reconstruction : ndarray, shape (nx, ny, nz)
            FDK 重建结果, [x, y, z] 布局
    """
    d_det = det_length / det_num
    theta = np.linspace(0, 2 * np.pi, ang_num, endpoint=False)
    vol_geom = create_vol_geom(vol_shape, vol_region)
    proj_geom = astra.create_proj_geom(
        "cone", d_det, d_det, det_num, det_num, theta,
        src_distance, det_distance
    )
    proj_id = astra.data3d.create("-sino", proj_geom, projection)
    rec_id = astra.data3d.create("-vol", vol_geom)
    cfg = astra.astra_dict("FDK_CUDA")
    cfg["ProjectionDataId"] = proj_id
    cfg["ReconstructionDataId"] = rec_id
    alg_id = astra.algorithm.create(cfg)
    astra.algorithm.run(alg_id)
    reconstruction = astra.data3d.get(rec_id)
    astra.algorithm.delete(alg_id)
    astra.data3d.delete(rec_id)
    astra.data3d.delete(proj_id)
    return reconstruction.transpose(2, 1, 0)


def compute_metrics(pred, gt):
    """
    计算重建体数据的 MSE / PSNR / SSIM (SSIM 按第三维逐层计算取均值).
    """
    data_range = float(gt.max() - gt.min())
    mse = mean_squared_error(gt, pred)
    psnr = peak_signal_noise_ratio(gt, pred, data_range=data_range)
    ssim = float(np.mean([
        structural_similarity(gt[..., i], pred[..., i], data_range=data_range)
        for i in range(gt.shape[2])
    ]))
    print(f"MSE: {mse:.6e}")
    print(f"PSNR: {psnr:.4f}")
    print(f"SSIM: {ssim:.4f}")
    return mse, psnr, ssim


def show_figs(figs, titles, layout=None, overrides=None, fig_path=None, show=True):
    """
    展示多幅 2D numpy 数组图像 (取自体的中间切片).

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


def main(vol_shape=128, ang_num=120, det_num=128,
         model="tiny", train_args=None, output=None, show=True, fdk=True):
    "三维锥束扫描重建示例: 模拟扫描数据并用 NeRF 重建图像"
    # 成像参数
    vol_region = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
    det_length = 4.0
    src_distance = 4.0
    det_distance = 4.0

    # 生成三维 Shepp-Logan 模体
    print("生成三维 Shepp-Logan 模体...")
    phantom = shepp_logan_phantom_3d(vol_shape, vol_region)

    # 模拟锥束扫描投影
    print("模拟锥束扫描投影...")
    projection, src_det_position = cone_project(
        phantom, vol_region, ang_num, det_num, det_length, src_distance, det_distance
    )

    # 创建 NeRF 模型并载入投影数据
    print(f"创建 NeRF 模型 (model={model}) 并载入投影数据...")
    nerf_model = NeRFModel(dim=3, model_name=model, encoder_name="hash_cuda")
    nerf_model.load_projection(
        src_det_position, projection.ravel(), vol_region=vol_region
    )

    # 训练模型并重建图像
    print("训练模型...")
    nerf_model.train(args_path=train_args)
    print("重建图像...")
    recon = nerf_model.reconstruct(recon_shape=vol_shape)

    # 结果评估
    print(f"重建完成, 图像形状: {recon.shape}")
    print("-- NeRF 重建 --")
    compute_metrics(recon, phantom)

    # FDK 参考重建
    recon_fdk = None
    if fdk:
        print("-- FDK 参考 --")
        recon_fdk = fdk_reconstruct(
            projection, vol_shape, vol_region, ang_num, det_num,
            det_length, src_distance, det_distance
        )
        compute_metrics(recon_fdk, phantom)

    # 结果展示与保存 (取三个方向的中间切片)
    mid = vol_shape // 2
    fig_path = None
    if output is not None:
        os.makedirs(output, exist_ok=True)
        fig_path = f"{output}/cone_reconstruction.png"
        np.savez(
            f"{output}/cone_reconstruction.npz",
            phantom=phantom, projection=projection,
            reconstruction=recon,
            **({"reconstruction_fdk": recon_fdk} if recon_fdk is not None else {}),
        )
    # 按照 [原图, 重建] 排列图像
    figs = [
        phantom[mid].T, recon[mid].T,
        phantom[:, mid, :].T, recon[:, mid, :].T,
        phantom[:, :, mid].T, recon[:, :, mid].T,
    ]
    titles = [
        "Phantom (xy)", "Recon (xy)",
        "Phantom (xz)", "Recon (xz)",
        "Phantom (yz)", "Recon (yz)",
    ]
    show_figs(
        figs=figs, titles=titles, layout=(3, 2),
        fig_path=fig_path, show=show,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CT-NeRF 三维锥束扫描重建示例")
    parser.add_argument("-s", "--vol-shape", type=int, default=128,
                        help="模体分辨率 (默认 128)")
    parser.add_argument("-a", "--ang-num", type=int, default=120,
                        help="投影角度数 (默认 120)")
    parser.add_argument("-d", "--det-num", type=int, default=128,
                        help="探测器行 / 列数目 (默认 128)")
    parser.add_argument("-m", "--model", type=str, default="tiny",
                        choices=["tiny", "tcnn"],
                        help="网络后端 (默认 tiny)")
    parser.add_argument("-t", "--train-args", type=str, default=None,
                        help="训练参数 CSV 文件路径, 默认使用内置默认值")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="结果输出目录, 默认不保存")
    parser.add_argument("--no-fdk", action="store_true",
                        help="跳过 FDK 参考重建")
    parser.add_argument("--no-show", action="store_true",
                        help="不弹出图像窗口")
    args = parser.parse_args()
    main(
        vol_shape=args.vol_shape,
        ang_num=args.ang_num,
        det_num=args.det_num,
        model=args.model,
        train_args=args.train_args,
        output=args.output,
        show=not args.no_show,
        fdk=not args.no_fdk,
    )
