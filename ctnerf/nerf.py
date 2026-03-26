"NeRF 神经网络封装"

import h5py
import numpy as np
import torch
from torch import Tensor
from tqdm import trange

from nerf.network import (
    NeRF,
    ClassicNeRF,
    TinyNeRF
)
from nerf.encoder import (
    Encoder,
    PositionEncoder,
    HashGridEncoder,
    HashGridEncoderCUDA
)

class NeRFModel():
    "NeRF 模型"
    # 可使用的具体模型与编码器列表
    model_registry: dict[str, NeRF] = {
        "classic": ClassicNeRF,
        "tiny": TinyNeRF
    }
    encoder_registry: dict[str, Encoder] = {
        "position": PositionEncoder,
        "hash": HashGridEncoder,
        "hash_cuda": HashGridEncoderCUDA
    }

    def __init__(self, vol_region, src_det_position, projection,
                model_name="tiny", encoder_name="hash", model_path=None,
                model_kwargs=None, encoder_kwargs=None):
        """
        构造 NeRF 模型

        Arguments
        ---------
            vol_region : ndarray, shape (dim, 2)
                待重建物体所在区域
            src_det_position : ndarray, shape (n, 2*dim)
                源与探测器的坐标
                第一维顺序与 projection 相对应
                第二维顺序按照 [sx, sy (,sz), dx, dy (,dz)] 排布
            projection : ndarray, shape (n, )
                投影数据(log)
                顺序与 src_det_position 相对应
            model_name : {"classic", "tiny"}, optional
                指定选用的 NeRF 网络结构, 默认值为 "tiny"
            encoder_name : {"position", "hash", "hash_cuda"}, optional
                指定选用的编码器, 默认值为 "hash"
            model_path : str | Path, optional
                模型参数的载入路径, 默认值为 None, 即无初始参数
            model_kwargs : dict, optional
                模型参数, 默认值为 None 
            encoder_kwargs : dict, optional
                编码器参数, 默认值为 None 
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 读取维度信息
        self.dim = src_det_position.shape[1] // 2
        # 载入编码器
        encoder = None
        if encoder_name in self.encoder_registry:
            if encoder_kwargs is None:
                encoder_kwargs = {}
            encoder_kwargs |= {"dim": self.dim}
            encoder = self.encoder_registry[encoder_name](**encoder_kwargs)
        else:
            raise ValueError(f"Unknown encoder: {encoder_name}")
        # 载入网络模型
        if model_name not in self.model_registry:
            raise ValueError(f"Unknown model: {model_name}")
        self.nerf :NeRF = self.model_registry[model_name](
            encoder, **(model_kwargs or {})).to(self.device)
        self.trained = False
        if model_path is not None:
            self.nerf.load_state_dict(torch.load(model_path, map_location=self.device))
            self.trained = True
        # 载入成像系统数据与投影
        self.src_det_position, self.projection = self._select_rays(
            vol_region, src_det_position, projection
        )

    def _adjust_to_the_boundary(self, region, src_det_position):
        """
        把源与探测器的坐标置于 region 区域边界, 同时标记与 region 相交的射线.
        
        Arguments
        ---------
            region : ndarray, shape (dim, 2)
                研究区域
            src_det_position : ndarray, shape (n, 2*dim)
                源与探测器的坐标

        Returns
        -------
            sdp_new_all : ndarray, shape (n, 2*dim)
                置于区域边界的所有源与探测器的坐标
            mask : ndarray, shape (n, )
                与 region 相交的射线的掩码
        """
        # 维度
        dim = region.shape[0]
        # 射线边界点
        n = src_det_position.shape[0]
        src = src_det_position[:, :dim]
        det = src_det_position[:, dim:]
        direction = det - src
        # 计算与正方形边界交点的参数值
        t_list = []
        with np.errstate(divide='ignore', invalid='ignore'):
            for i in range(dim):
                s = src[:, i]
                v = direction[:, i]
                t_min = np.where(np.isclose(v, 0), -np.inf, (region[i, 0] - s) / v)
                t_max = np.where(np.isclose(v, 0),  np.inf, (region[i, 1] - s) / v)
                t_list.append(t_min)
                t_list.append(t_max)
        # 对参数值进行排序
        t_all = np.stack(t_list, axis=1)
        t_sorted = np.sort(t_all, axis=1)
        # 计算待定交点
        t_intersection = t_sorted[:, dim-1:dim+1]
        intersections = src[:,None,:] + t_intersection[:,:,None] * direction[:,None,:]
        sdp_new_all = intersections.reshape(n, 2*dim)
        # 判断是否真正相交
        mid = intersections.mean(axis=1)
        mask = np.ones(n, dtype=bool)
        for i in range(dim):
            mask &= (mid[:,i] >= region[i,0]) & (mid[:,i] <= region[i,1])
        return sdp_new_all, mask

    def _select_rays(self, region, src_det_position, projection, eps=1e-12):
        """
        把源与探测器的坐标置于 region 区域边界, 同时剔除不在该区域的数据, 之后把坐标做归一化.
        
        Arguments
        ---------
            region : ndarray, shape (dim, 2)
                研究区域
            src_det_position : ndarray, shape (n, 2*dim)
                源与探测器的坐标
            projection : ndarray, shape (n, )
                投影数据

        Returns
        -------
            sdp_ts : Tensor, shape (m, 2*dim)
                筛选后的置于区域边界的源与探测器的归一化坐标
            p_ts : Tensor, shape (m, )
                筛选后的投影数据, 用射线长度做归一化
        """
        dim = region.shape[0]
        sdp_np, mask = self._adjust_to_the_boundary(region, src_det_position)
        # 交线长度
        rays_len = np.linalg.norm(sdp_np[mask,:dim] - sdp_np[mask,dim:], axis=1)
        # 坐标归一化
        region_mins = np.tile(region[:, 0], 2)
        region_maxs = np.tile(region[:, 1], 2)
        scales = region_maxs - region_mins
        # 转化为 Tensor
        sdp_ts = torch.as_tensor(np.clip((sdp_np[mask] - region_mins) / scales, 0.0, 1.0),
                                 dtype=torch.float32, device=self.device)
        p_ts = torch.as_tensor(projection[mask] / (rays_len + eps),
                               dtype=torch.float32, device=self.device)
        return sdp_ts, p_ts

    def _sample_rays_from_idx(self, idx: Tensor, num_sample):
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
        rays : Tensor, shape (ray_batch, num_sample, dim)
            射线采样点坐标
        """
        src_det_chosen = self.src_det_position[idx]
        # 拆分源和探测器坐标
        src = src_det_chosen[:, :self.dim]
        det = src_det_chosen[:, self.dim:2*self.dim]
        # 参数值
        t = (torch.arange(num_sample, device=self.device)[None, :] +
             torch.rand(len(idx), num_sample, device=self.device)) / num_sample
        # 坐标计算
        rays = src[:, None, :] + (det - src)[:, None, :] * t[:, :, None]
        return rays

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
            pts = rays_batch.view(ray_batch * num_sample, -1)
            mu = self.nerf(pts).view(ray_batch, num_sample)
            proj_pred = mu.mean(dim=1)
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

    def compute_voxel_loss(self, vol_shape, ray_batch=1024, num_sample=1024):
        """
        计算每个射线的投影 loss, 并将其反投影到体素网格上, 得到体素 loss 分布

        Arguments
        ---------
        vol_shape : int | ndarray, shape (dim, ) | list, len = dim
            指定体素网格的分辨率, 如果为 int, 则表示每个维度的分辨率相同
        ray_batch : int
            每轮选取射线数目
        num_sample : int
            每条射线采样点数目

        Returns
        -------
        voxel_loss : np.ndarray, shape vol_shape
            体素 loss 分布
        """
        # 体素网格
        if np.isscalar(vol_shape):
            vol_shape = tuple(np.full(self.dim, int(vol_shape)))
        else:
            vol_shape = np.asarray(vol_shape, dtype=int)
            if vol_shape.shape != (self.dim,):
                raise ValueError(f"vol_shape.shape must be ({self.dim},)")
            vol_shape = tuple(vol_shape)
        scale = torch.tensor(vol_shape, device=self.device)
        # 总投影线数目
        total_ray_num = self.projection.shape[0]
        # 初始化体素 loss 累积数组
        num_voxels = int(np.prod(vol_shape))
        voxel_loss = torch.zeros(num_voxels, device=self.device)
        voxel_count = torch.zeros(num_voxels, device=self.device)
        # 遍历所有射线
        with torch.no_grad():
            for start in trange(0, total_ray_num, ray_batch, desc="Computing voxel loss"):
                # 按序选取射线
                end = min(start + ray_batch, total_ray_num)
                idx = torch.arange(start, end, device=self.device)
                proj_batch = self.projection[idx]
                # 射线采样点生成
                rays_batch = self._sample_rays_from_idx(idx, num_sample)
                # 前向投影
                pts = rays_batch.view(len(idx) * num_sample, -1)
                mu = self.nerf(pts).view(len(idx), num_sample)
                proj_pred = mu.mean(dim=1)
                # 损失计算
                loss_per_ray = (proj_pred - proj_batch)**2
                loss_per_point = loss_per_ray.repeat_interleave(num_sample) / num_sample
                # 将每条射线的 loss 分配到体素网格
                idx_grid = torch.floor(pts * scale).long()
                for d in range(self.dim):
                    idx_grid[:, d].clamp_(0, vol_shape[d] - 1)
                # 转化为线性索引
                linear_idx = idx_grid[:, 0]
                for d in range(1, self.dim):
                    linear_idx = linear_idx * vol_shape[d] + idx_grid[:, d]
                # 累积 loss 到体素
                voxel_loss.index_add_(0, linear_idx, loss_per_point)
                voxel_count.index_add_(0, linear_idx, torch.ones_like(loss_per_point))
        # 归一化每个 voxel 的平均 loss
        mask = voxel_count > 0
        voxel_loss[mask] /= voxel_count[mask]
        voxel_loss_np = voxel_loss.reshape(vol_shape).cpu().numpy()
        return voxel_loss_np

    def reconstruct(self, recon_shape, batch=65536):
        """
        重建图像

        Arguments
        ---------
            recon_shape : int | ndarray, shape (dim, ) | list, len = dim
                指定重建图像的分辨率, 如果为 int, 则表示每个维度的分辨率相同 
            batch : int
                每轮循环重建的像素点数

        Returns
        -------
            rec : ndarray
                重建的图像
        """
        if not self.trained:
            self.train()
        # 重建的分辨率
        if isinstance(recon_shape, int):
            recon_shape = [recon_shape] * self.dim
        else:
            recon_shape = list(recon_shape)
        # 重建网格构建
        grids = []
        for size in recon_shape:
            step = 1.0 / size
            point_start = step / 2
            point_end = 1.0 - step / 2
            grids.append(torch.linspace(point_start, point_end, size, device=self.device))
        mesh = torch.meshgrid(*grids, indexing='ij')
        points = torch.stack(mesh, dim=-1).view(-1, self.dim)
        # 重建结果生成
        with torch.no_grad():
            rec_list = []
            for i in range(0, points.shape[0], batch):
                rec_list.append(self.nerf(points[i:i+batch]))
        rec = torch.cat(rec_list, dim=0).view(*recon_shape).cpu().numpy()
        return rec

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
