"NeRF 神经网络封装"

import h5py
import numpy as np
import torch
from torch import Tensor
from tqdm import trange

from nerf.classic_nerf_2d import ClassicNeRF2D
from nerf.fourier_nerf_2d import FourierNeRF2D

MODEL_REGISTRY = {
    "classic2d": ClassicNeRF2D,
    "fourier2d": FourierNeRF2D,
}

class NeRFModel():
    "NeRF 模型"
    def __init__(self, vol_length, src_det_position, projection,
                 model_name="classic2d", model_path=None, **model_kwargs):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 载入网络模型
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")
        self.nerf = MODEL_REGISTRY[model_name](**model_kwargs).to(self.device)
        self.trained = False
        if model_path is not None:
            self.nerf.load_state_dict(torch.load(model_path, map_location=self.device))
            self.trained = True
        # 载入成像系统数据与投影
        self.vol_length = vol_length
        self.src_det_position, self.projection = self._preprocess_rays(src_det_position, projection)

    def _preprocess_rays(self, src_det_position, projection):
        "把源与探测器的坐标置于成像区域边界, 如果与成像区域无交点则删去相关数据"
        # 区域边界
        half = self.vol_length / 2
        # 射线边界点
        n = src_det_position.shape[0]
        x1, y1, x2, y2 = src_det_position.T
        dx = x2 - x1
        dy = y2 - y1
        # 计算与正方形边界交点的参数值
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.where(np.isclose(dx, 0), -np.inf, (-half - x1) / dx)
            t2 = np.where(np.isclose(dx, 0),  np.inf, ( half - x1) / dx)
            t3 = np.where(np.isclose(dy, 0), -np.inf, (-half - y1) / dy)
            t4 = np.where(np.isclose(dy, 0),  np.inf, ( half - y1) / dy)
        # 对参数值进行排序
        t_all = np.stack([t1, t2, t3, t4], axis=1)
        t_sorted = np.sort(t_all, axis=1)
        # 计算待定交点
        t_intersection = t_sorted[:, 1:3]
        x_intersection = x1[:,None] + t_intersection * dx[:,None]
        y_intersection = y1[:,None] + t_intersection * dy[:,None]
        intersections = np.stack([x_intersection, y_intersection], axis=2).reshape(n, 4)
        # 判断是否真正相交
        x_mid = x_intersection.mean(axis=1)
        y_mid = y_intersection.mean(axis=1)
        idx = (
            (x_mid >= -half) & (x_mid <= half) &
            (y_mid >= -half) & (y_mid <= half)
        )
        # 删除冗余数据
        intersections_torch = torch.as_tensor(intersections[idx],
                                              dtype=torch.float32, device=self.device)
        projection_torch = torch.as_tensor(projection[idx],
                                           dtype=torch.float32, device=self.device)
        return intersections_torch, projection_torch

    def _sample_rays_from_idx(self, idx:Tensor, num_sample):
        """
        动态射线采样.
        
        Arguments
        ---------
        idx : Tensor, shape (ray_batch, )
            射线编号
        num_sample : int
            每条射线采样点数目
        
        Returns
        -------
        rays : Tensor, shape (ray_batch, num_sample, 2)
            射线采样点坐标, [x, y]
        """
        src_det_chosen = self.src_det_position[idx]
        x_src = src_det_chosen[:, 0]
        y_src = src_det_chosen[:, 1]
        x_det = src_det_chosen[:, 2]
        y_det = src_det_chosen[:, 3]
        # 参数值
        t = (torch.arange(num_sample, device=self.device)[None, :] +
             torch.rand(len(idx), num_sample, device=self.device)) / num_sample
        # 坐标计算
        x = x_src[:, None] + (x_det - x_src)[:, None] * t
        y = y_src[:, None] + (y_det - y_src)[:, None] * t
        return torch.stack([x, y], dim=-1)

    def train(self, lr_init=3e-4, epoch=10000, ray_batch=2048, num_sample=1024,
              model_path=None, config_path=None):
        """
        模型训练

        Arguments
        ---------
        lr : float
            学习率
        epoch : int
            训练轮数
        ray_batch : int
            每轮选取射线数目
        num_sample : int
            每条射线采样点数目
        model_path : str
            模型参数保存位置, 为 None 则不保存
        """
        # 优化器设置
        opt = torch.optim.Adam(self.nerf.parameters(), lr=lr_init)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda step: 0.1 ** (step / epoch)
        )
        # 总投影线数目
        total_ray_num = self.projection.shape[0]
        # 进度条设置
        progress_bar = trange(epoch, desc="Training")
        # 训练过程
        loss_list = []
        for _ in progress_bar:
            # 开始训练
            opt.zero_grad()
            # 随机选取射线
            idx = torch.randint(0, total_ray_num, (ray_batch,), device=self.device)
            proj_batch = self.projection[idx]
            # 射线采样点生成
            rays_batch = self._sample_rays_from_idx(idx, num_sample)
            # 前向投影
            pts = rays_batch.view(-1, 2)
            mu = self.nerf(pts).view(ray_batch, num_sample)
            # 使用射线真实长度作归一化
            rays_len = torch.norm(rays_batch[:, -1, :] - rays_batch[:, 0, :], dim=1)
            ds = rays_len[:, None] / num_sample
            proj_pred = (mu * ds).sum(dim=1)
            # 损失计算
            loss = torch.nn.functional.mse_loss(proj_pred, proj_batch)
            loss_list.append(loss.item())
            # 反向传播
            loss.backward()
            opt.step()
            scheduler.step()
            progress_bar.set_postfix(
                loss=f"{loss.item():.4e}",
                lr=f"{opt.param_groups[0]['lr']:.2e}"
            )
        # 结果保存
        if model_path is not None:
            torch.save(self.nerf.state_dict(), model_path)
        if config_path is not None:
            self.save_config(config_path, lr_init, epoch, ray_batch, num_sample, loss_list)
        self.trained = True

    def reconstruct(self, recon_size, batch=65536):
        "重建结果"
        if not self.trained:
            self.train()
        # 重建网格构建
        step = self.vol_length / recon_size
        point_start = - self.vol_length / 2 + step / 2
        point_end = self.vol_length / 2 - step / 2
        xs = torch.linspace(point_start, point_end, recon_size, device=self.device)
        ys = torch.linspace(point_start, point_end, recon_size, device=self.device)
        x_mg, y_mg = torch.meshgrid(xs, ys, indexing='ij')
        points = torch.stack([x_mg, y_mg], dim=-1).view(-1, 2)
        # 重建结果生成
        with torch.no_grad():
            rec = []
            for i in range(0, points.shape[0], batch):
                rec.append(self.nerf(points[i:i+batch]))
            rec = torch.cat(rec, dim=0).view(recon_size, recon_size).cpu().numpy()
        return rec.T

    def save_config(self, path, lr_init, epoch, ray_batch, num_sample, loss):
        "保存模型参数与训练过程的信息"
        with h5py.File(path, "w") as f:
            # 模型参数
            for key, value in self.nerf.get_config().items():
                f.attrs[key] = value
            # 训练参数
            f.attrs["lr_init"] = lr_init
            f.attrs["epoch"] = epoch
            f.attrs["ray_batch"] = ray_batch
            f.attrs["num_sample"] = num_sample
            # loss
            f.create_dataset("loss", data=np.array(loss))
