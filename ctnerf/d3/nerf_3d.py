"3D NeRF 神经网络封装"

import numpy as np
import torch
from torch import Tensor

from nerf.nerf import NeRFModel

class NeRFModel3D(NeRFModel):
    "3D NeRF 模型"
    def __init__(self, vol_length, vol_height, src_det_position, projection,
                 model_name="classic", encoder_name="position", model_path=None,
                 model_kwargs=None, encoder_kwargs=None):
        if encoder_kwargs is None:
            encoder_kwargs = {}
        encoder_kwargs |= {"dim": 3}
        self.vol_height = vol_height
        super().__init__(vol_length, src_det_position, projection,
                         model_name, encoder_name, model_path,
                         model_kwargs, encoder_kwargs)

    def _preprocess_rays(self, src_det_position, projection):
        "把源与探测器的坐标置于成像区域边界, 如果与成像区域无交点则删去相关数据"
        # 区域边界
        half_length = self.vol_length / 2
        half_height = self.vol_height / 2
        # 射线边界点
        n = src_det_position.shape[0]
        x1, y1, z1, x2, y2, z2 = src_det_position.T
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1
        # 计算与正方形边界交点的参数值
        with np.errstate(divide='ignore', invalid='ignore'):
            t1 = np.where(np.isclose(dx, 0), -np.inf, (-half_length - x1) / dx)
            t2 = np.where(np.isclose(dx, 0),  np.inf, ( half_length - x1) / dx)
            t3 = np.where(np.isclose(dy, 0), -np.inf, (-half_length - y1) / dy)
            t4 = np.where(np.isclose(dy, 0),  np.inf, ( half_length - y1) / dy)
            t5 = np.where(np.isclose(dz, 0), -np.inf, (-half_height - z1) / dz)
            t6 = np.where(np.isclose(dz, 0),  np.inf, ( half_height - z1) / dz)
        # 对参数值进行排序
        t_all = np.stack([t1, t2, t3, t4, t5, t6], axis=1)
        t_sorted = np.sort(t_all, axis=1)
        # 计算待定交点
        t_intersection = t_sorted[:, 2:4]
        x_intersection = x1[:,None] + t_intersection * dx[:,None]
        y_intersection = y1[:,None] + t_intersection * dy[:,None]
        z_intersection = z1[:,None] + t_intersection * dz[:,None]
        intersections = np.stack([x_intersection, y_intersection, z_intersection],
                                 axis=2).reshape(n, 6)
        # 判断是否真正相交
        x_mid = x_intersection.mean(axis=1)
        y_mid = y_intersection.mean(axis=1)
        z_mid = z_intersection.mean(axis=1)
        idx = (
            (x_mid >= -half_length) & (x_mid <= half_length) &
            (y_mid >= -half_length) & (y_mid <= half_length) &
            (z_mid >= -half_height) & (z_mid <= half_height)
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
        rays : Tensor, shape (ray_batch, num_sample, 3)
            射线采样点坐标, [x, y, z]
        """
        src_det_chosen = self.src_det_position[idx]
        x_src = src_det_chosen[:, 0]
        y_src = src_det_chosen[:, 1]
        z_src = src_det_chosen[:, 2]
        x_det = src_det_chosen[:, 3]
        y_det = src_det_chosen[:, 4]
        z_det = src_det_chosen[:, 5]
        # 参数值
        t = (torch.arange(num_sample, device=self.device)[None, :] +
             torch.rand(len(idx), num_sample, device=self.device)) / num_sample
        # 坐标计算
        x = x_src[:, None] + (x_det - x_src)[:, None] * t
        y = y_src[:, None] + (y_det - y_src)[:, None] * t
        z = z_src[:, None] + (z_det - z_src)[:, None] * t
        return torch.stack([x, y, z], dim=-1)

    def reconstruct(self, recon_size, batch=65536, recon_layers=None):
        "重建结果"
        if not self.trained:
            self.train()
        # 重建网格构建
        step = self.vol_length / recon_size
        point_start = - self.vol_length / 2 + step / 2
        point_end = self.vol_length / 2 - step / 2
        xs = torch.linspace(point_start, point_end, recon_size, device=self.device)
        ys = torch.linspace(point_start, point_end, recon_size, device=self.device)
        if recon_layers is None:
            recon_layers = recon_size
        zs = torch.linspace(
            - self.vol_height / 2 + self.vol_height / recon_layers / 2,
            self.vol_height / 2 - self.vol_height / recon_layers / 2,
            recon_layers, device=self.device
        )
        x_mg, y_mg, z_mg = torch.meshgrid(xs, ys, zs, indexing='ij')
        points = torch.stack([x_mg, y_mg, z_mg], dim=-1).view(-1, 3)
        # 重建结果生成
        with torch.no_grad():
            rec = []
            for i in range(0, points.shape[0], batch):
                rec.append(self.nerf(points[i:i+batch]))
            rec = torch.cat(rec, dim=0).view(recon_size, recon_size, recon_layers).cpu().numpy()
        return rec
