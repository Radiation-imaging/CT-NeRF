"NeRF 神经网络封装"

import numpy as np
import torch
from torch import Tensor
from tqdm import trange

from nerf.classic_nerf_2d import ClassicNeRF2D
from nerf.fourier_nerf_2d import FourierNeRF2D
from nerf.regularizers import tv_reg

MODEL_REGISTRY = {
    "classic2d": ClassicNeRF2D,
    "fourier2d": FourierNeRF2D,
}

class NeRFModel():
    "NeRF 模型"
    def __init__(self, imaging_system, model_name="classic2d", model_path=None, **model_kwargs):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 载入网络模型
        if model_name not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_name}")
        self.nerf = MODEL_REGISTRY[model_name](**model_kwargs).to(self.device)
        self.trained = False
        if model_path is not None:
            self.nerf.load_state_dict(torch.load(model_path, map_location=self.device))
            self.trained = True
        # 载入扫描数据
        self.vol_size = imaging_system.vol_size
        self.vol_length = imaging_system.vol_length
        self.src_num = imaging_system.src_num
        self.src_length = imaging_system.src_length
        self.src_distance = imaging_system.src_distance
        self.det_num = imaging_system.det_num
        self.det_length = imaging_system.det_length
        self.det_distance = imaging_system.det_distance
        self.projection_b2t = imaging_system.projection_b2t
        self.projection_l2r = imaging_system.projection_l2r
        # 射线源与探测器坐标
        self.src_x = np.linspace(-self.src_length / 2, self.src_length / 2,
                                 self.src_num, dtype=np.float32)
        self.src_y = - self.src_distance
        self.det_x = np.linspace(-self.det_length / 2, self.det_length / 2,
                                 self.det_num, dtype=np.float32)
        self.det_y = self.det_distance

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
        # 待采样射线选取
        i = idx // self.det_num
        j = idx %  self.det_num
        x_src = torch.tensor(self.src_x, device=self.device)[i]
        x_det = torch.tensor(self.det_x, device=self.device)[j]
        # 参数值
        t = (torch.arange(num_sample, device=self.device)[None, :] +
             torch.rand(len(idx), num_sample, device=self.device)) / num_sample
        # 坐标计算
        x = x_src[:, None] + (x_det - x_src)[:, None] * t
        y = self.src_y + (self.det_y - self.src_y) * t
        return torch.stack([x, y], dim=-1)

    def train(self, lr_init=3e-4, epoch=10000, ray_batch=2048, num_sample=1024, model_path=None):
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
        # 投影数据转化为张量
        proj_b2t_np = np.ravel(self.projection_b2t).astype(np.float32)
        proj_b2t = torch.from_numpy(proj_b2t_np).to(self.device)
        proj_l2r_np = np.ravel(self.projection_l2r).astype(np.float32)
        proj_l2r = torch.from_numpy(proj_l2r_np).to(self.device)
        # 总投影线数目
        total_ray_num = proj_b2t.shape[0]
        # 进度条设置
        progress_bar = trange(epoch, desc="Training")
        # 训练过程
        for step in progress_bar:
            # 更新学习率
            lr_new = lr_init * (0.1 ** (step / epoch))
            for param_group in opt.param_groups:
                param_group['lr'] = lr_new
            # 开始训练
            opt.zero_grad()
            # 随机选取射线
            idx_b2t = torch.randint(0, total_ray_num, (ray_batch // 2,), device=self.device)
            proj_batch1 = proj_b2t[idx_b2t]
            idx_l2r = torch.randint(0, total_ray_num, (ray_batch // 2,), device=self.device)
            proj_batch2 = proj_l2r[idx_l2r]
            proj_batch = torch.cat([proj_batch1, proj_batch2], dim=0)
            # 射线采样点生成
            rays_batch1 = self._sample_rays_from_idx(idx_b2t, num_sample)
            rays_batch2xy = self._sample_rays_from_idx(idx_l2r, num_sample)
            rays_batch2x = rays_batch2xy[..., 0]
            rays_batch2y = rays_batch2xy[..., 1]
            rays_batch2 = torch.stack([rays_batch2y, - rays_batch2x], dim=-1)
            rays_batch = torch.cat([rays_batch1, rays_batch2], dim=0)
            # 前向投影
            pts = rays_batch.view(-1, 2)
            mu = self.nerf(pts).view(ray_batch, num_sample)
            # 使用射线真实长度作归一化
            rays_len = torch.norm(rays_batch[:, -1, :] - rays_batch[:, 0, :], dim=1)
            ds = rays_len[:, None] / num_sample
            proj_pred = (mu * ds).sum(dim=1)
            # 损失计算
            loss_proj = torch.nn.functional.mse_loss(proj_pred, proj_batch)
            loss_tv = tv_reg(self.nerf, self.device, weight=4e-5)
            loss = loss_proj + loss_tv
            # 反向传播
            loss.backward()
            opt.step()
            progress_bar.set_postfix(loss=f"{loss.item():.4e}")
        # 结果保存
        if model_path is not None:
            torch.save(self.nerf.state_dict(), model_path)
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
