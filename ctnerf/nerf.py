"NeRF 神经网络封装"

from abc import ABC, abstractmethod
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

class NeRFModel(ABC):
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

    def __init__(self, vol_length, src_det_position, projection,
                model_name="classic", encoder_name="hash", model_path=None,
                model_kwargs=None, encoder_kwargs=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 载入编码器
        encoder = None
        if encoder_name in self.encoder_registry:
            if "hash" in encoder_name:
                if encoder_kwargs is None:
                    encoder_kwargs = {}
                encoder_kwargs |= {
                    "bound_min": -vol_length / 2,
                    "bound_max":  vol_length / 2
                }
            encoder = self.encoder_registry[encoder_name](**(encoder_kwargs or {}))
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
        self.vol_length = vol_length
        self.src_det_position, self.projection = self._preprocess_rays(src_det_position, projection)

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

    def _select_rays(self, region, src_det_position, projection):
        """
        把源与探测器的坐标置于 region 区域边界, 同时剔除不在该区域的数据.
        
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
                筛选后的置于区域边界的源与探测器的坐标
            p_ts : Tensor, shape (m, )
                筛选后的投影数据
        """
        sdp_np, mask = self._adjust_to_the_boundary(region, src_det_position)
        # 转化为 Tensor
        sdp_ts = torch.as_tensor(sdp_np[mask], dtype=torch.float32, device=self.device)
        p_ts = torch.as_tensor(projection[mask], dtype=torch.float32, device=self.device)
        return sdp_ts, p_ts

    @abstractmethod
    def _preprocess_rays(self, src_det_position, projection):
        "预处理源与探测器坐标及投影数据"

    @abstractmethod
    def _sample_rays_from_idx(self, idx:Tensor, num_sample):
        "动态射线采样"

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

    @abstractmethod
    def reconstruct(self, recon_size, batch=65536):
        "重建结果"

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
