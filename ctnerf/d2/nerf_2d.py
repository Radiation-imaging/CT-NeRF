"NeRF 神经网络封装"

import numpy as np
import torch
from torch import Tensor

from nerf.nerf import NeRFModel

class NeRFModel2D(NeRFModel):
    "2D NeRF 模型"
    def __init__(self, vol_length, src_det_position, projection,
                 model_name="classic", encoder_name="position", model_path=None,
                 model_kwargs=None, encoder_kwargs=None):
        if encoder_kwargs is None:
            encoder_kwargs = {}
        encoder_kwargs |= {"dim" : 2}
        super().__init__(vol_length, src_det_position, projection,
                         model_name, encoder_name, model_path,
                         model_kwargs, encoder_kwargs)

    def _preprocess_rays(self, src_det_position, projection):
        "预处理源与探测器坐标及投影数据"
        # 区域边界
        half = self.vol_length / 2
        region = np.array([
            [-half, half],
            [-half, half]
        ])
        # 筛选数据
        return self._select_rays(region, src_det_position, projection)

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
        return rec
