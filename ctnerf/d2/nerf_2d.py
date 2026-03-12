"NeRF 神经网络封装"

import numpy as np
import torch
from torch import Tensor

from nerf.nerf import NeRFModel
from nerf.d2.classic_nerf_2d import ClassicNeRF2D
from nerf.d2.fourier_nerf_2d import FourierNeRF2D

class NeRFModel2D(NeRFModel):
    "NeRF 模型"
    model_registry = {**NeRFModel.model_registry,
        "classic2d": ClassicNeRF2D,
        "fourier2d": FourierNeRF2D,
    }

    def __init__(self, vol_length, src_det_position, projection,
                 model_name="classic2d", encoder_name="position", model_path=None,
                 model_kwargs=None, encoder_kwargs=None):
        if encoder_kwargs is None:
            encoder_kwargs = {}
        encoder_kwargs |= {"dim" : 2}
        super().__init__(vol_length, src_det_position, projection,
                         model_name, encoder_name, model_path,
                         model_kwargs, encoder_kwargs)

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
