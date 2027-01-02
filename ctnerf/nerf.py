"""
NeRF 神经网络封装模块.

该模块提供 NeRFModel 类, 用于封装 NeRF 模型的训练, 推理和重建功能.
支持从投影数据或体模数据进行训练, 并提供差异图重建功能.

Classes
-------
NeRFModel
    NeRF 模型封装类, 提供完整的训练和重建流程
"""

import h5py
import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F
from tqdm import trange

from ctnerf.utils.train_config import TrainConfig
from ctnerf.utils.regularizers import tv_reg_fd, plus_tv_reg_fd, minus_tv_reg_fd

from ctnerf.network import (
    NeRF,
    ClassicNeRF,
    TinyNeRF,
    TcnnNeRF,
)
from ctnerf.network.tcnn_nerf import hash_encoding_config
from ctnerf.encoder import (
    Encoder,
    FourierEncoder,
    HashGridEncoder,
    HashGridEncoderCUDA
)



class NeRFModel():
    """
    NeRF 模型封装类

    该类封装了 NeRF 模型的创建, 训练, 推理和重建功能.
    支持从投影数据或体模数据进行训练, 并提供差异图重建功能.

    Attributes
    ----------
        dim : int
            模型维度
        nerf : NeRF
            NeRF 网络实例
        trained : bool
            模型是否已训练
    """

    # 可使用的具体模型与编码器列表
    model_registry: dict[str, NeRF] = {
        "classic": ClassicNeRF,
        "tiny": TinyNeRF,
        "tcnn": TcnnNeRF,
    }
    encoder_registry: dict[str, Encoder] = {
        "fourier": FourierEncoder,
        "hash": HashGridEncoder,
        "hash_cuda": HashGridEncoderCUDA
    }

    def __init__(
            self,
            dim,
            model_name="tiny",
            encoder_name="hash_cuda",
            model_path=None,
            model_kwargs=None,
            encoder_kwargs=None
        ):
        """
        构造 NeRF 模型

        Arguments
        ---------
            dim : int
                NeRF 模型的维度
            model_name : {"classic", "tiny", "tcnn"}
                指定选用的 NeRF 网络结构, 默认值为 "tiny"
            encoder_name : {"fourier", "hash", "hash_cuda"}
                指定选用的编码器, 默认值为 "hash_cuda";
                model_name="tcnn" 时忽略此参数
            model_path : str | Path
                模型参数的载入路径, 默认值为 None, 即无初始参数
            model_kwargs : dict
                模型参数, 默认值为 None
            encoder_kwargs : dict
                编码器参数, 默认值为 None
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # 维度
        self.dim = dim
        # 载入网络模型
        if model_name not in self.model_registry:
            raise ValueError(f"Unknown model: {model_name}")
        if model_name == "tcnn":  # 编码器与网络融合
            if encoder_kwargs is None:
                encoder_kwargs = {}
            self.nerf = TcnnNeRF(dim=self.dim,
                encoding_config=hash_encoding_config(encoder_kwargs),
                **(model_kwargs or {})).to(self.device)
        else:
            # 载入编码器
            encoder = None
            if encoder_name in self.encoder_registry:
                if encoder_kwargs is None:
                    encoder_kwargs = {}
                encoder_kwargs |= {"dim": self.dim}
                encoder = self.encoder_registry[encoder_name](**encoder_kwargs)
            else:
                raise ValueError(f"Unknown encoder: {encoder_name}")
            self.nerf: NeRF = self.model_registry[model_name](
                encoder, **(model_kwargs or {})).to(self.device)
        self.trained = False
        if model_path is not None:
            self.nerf.load_state_dict(torch.load(model_path, map_location=self.device))
            self.trained = True
        # 数据声明
        self.src_det_position: Tensor = None
        self.projection: Tensor = None
        self.phantom: Tensor = None
        # _sample_points 的常量张量缓存
        self._sample_cache = None
        self._sample_consts = None

    def load_phantom(self, phantom):
        """
        载入体模为 Tensor

        Arguments
        ---------
            phantom : ndarray
                体模数据
        """
        self.phantom = torch.as_tensor(phantom, dtype=torch.float32, device=self.device)

    def load_projection(self, src_det_position, projection, tensor=False, vol_region=None):
        """
        载入射线源探测器位置与投影数据为 Tensor.

        Arguments
        ---------
            src_det_position : ndarray, shape (n, 2*dim)
                源与探测器的坐标
                第一维顺序与 projection 相对应
                第二维顺序按照 [sx, sy (,sz), dx, dy (,dz)] 排布
            projection : ndarray, shape (n, )
                投影数据(log)
                顺序与 src_det_position 相对应
            tensor : bool
                表示所传入的数据是否为 Tensor:
                    - 若为 True, 则直接导入
                    - 若为 False, 则需要通过 vol_region 作为区域边界处理后导入
            vol_region : ndarray, shape (dim, 2)
                待重建物体所在区域
        """
        # 载入成像系统数据与投影
        if tensor:
            self.src_det_position = src_det_position
            self.projection = projection
        else:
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

    def _sample_points(self, num_sample, interpolation=False):
        """
        随机采样点并查询 mu 值.

        Arguments
        ---------
            num_sample : int
                采样点数量
            interpolation : bool
                是否启用插值计算 mu 值, 默认为 False

        Returns
        -------
            pts : Tensor, shape (m, dim)
                采样点坐标, 范围为 [0, 1]
            mu : Tensor, shape (N, )
                对应采样点的 mu 值
        """
        # 获取维度与 phantom 的 shape 信息
        dim = self.dim
        shape = self.phantom.shape
        # 采样点生成
        pts = torch.rand(num_sample, dim, device=self.device)

        # 缓存常量张量, 包括尺寸与值限制
        if self._sample_cache != (tuple(shape), interpolation):
            size = torch.tensor(shape, device=self.device, dtype=torch.float32)
            max_tensor = torch.nextafter(torch.tensor(shape, device=self.device) - 1,
                                         torch.tensor(-float('inf'), device=self.device))
            zero = torch.tensor(0.0, device=self.device)
            self._sample_cache = (tuple(shape), interpolation)
            self._sample_consts = (size, max_tensor, zero)
        size, max_tensor, zero = self._sample_consts

        # 启用插值
        if interpolation:
            # 计算采样点对应的索引
            coords = torch.clamp(pts * size - 0.5, min=zero, max=max_tensor)
            # 采样点所在体素顶点的索引
            idx0 = torch.floor(coords).long()
            idx1 = idx0 + 1
            # 插值权重
            w = coords - idx0.float()
            # 沿各个方向进行插值
            mu = 0.0
            for corner in range(2**dim):  # 遍历体素的所有顶点
                weight = 1.0
                idx = []
                for d in range(dim):
                    if (corner >> d) & 1:  # 若为较大索引点
                        idx.append(idx1[:, d])
                        weight *= w[:, d]
                    else:  # 若为较小索引点
                        idx.append(idx0[:, d])
                        weight *= (1 - w[:, d])
                val = self.phantom[tuple(idx)]
                mu = mu + weight * val

        # 不启用插值
        else:
            # 计算采样点对应的索引
            idx = (pts * size).long()
            # 防止越界
            for d in range(dim):
                idx[:, d] = torch.clamp(idx[:, d], 0, shape[d]-1)
            # 直接取体素值
            mu = self.phantom[tuple(idx[:, i] for i in range(dim))]

        # 返回结果
        return pts, mu.unsqueeze(-1)

    def train_phantom(
            self,
            epoch=10000,
            lr_init=1e-3,
            num_sample=65536,
            interpolation=False,
            model_path=None,
            log_interval=100,
        ):
        """
        用体模数据进行模型训练.

        Arguments
        ---------
            epoch : int
                训练轮数, 默认值为 10000
            lr_init : float
                初始学习率, 默认值为 1e-3
            num_sample : int
                每轮采样点数, 默认值为 65536
            interpolation : bool
                是否启用插值, 默认值为 False
            model_path : str
                模型参数保存路径, 默认值为 None, 表示不保存
            log_interval : int
                每多少步回读一次 loss 并刷新进度条, 默认值为 100
        """
        if self.phantom is None:
            raise RuntimeError("phantom has not been loaded yet")
        # 优化器设置
        opt = torch.optim.Adam(self.nerf.parameters(), lr=lr_init)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lr_lambda=lambda step: 0.1 ** (step / epoch)
        )
        # 进度条设置
        progress_bar = trange(epoch, desc="Loading Phantom")
        # 逐步 loss 记录在 GPU 上, 每 log_interval 步批量回读一次, 避免每步同步
        loss_log = torch.empty(epoch, device=self.device)
        log_start = 0
        # 训练过程
        for step in progress_bar:
            # 开始训练
            opt.zero_grad()
            # 采样点生成与 mu 值查询
            pts, mu_true = self._sample_points(num_sample, interpolation)
            # NeRF 模型中的 mu 值查询
            mu_pred = self.nerf(pts)
            # 损失计算
            loss = F.mse_loss(mu_pred, mu_true)
            # 反向传播
            loss.backward()
            opt.step()
            scheduler.step()
            loss_log[step] = loss.detach()
            # 每 log_interval 步回读一次 loss 并刷新显示
            if step % log_interval == log_interval - 1 or step == epoch - 1:
                chunk = loss_log[log_start:step + 1].tolist()
                log_start = step + 1
                progress_bar.set_postfix(
                    loss=f"{chunk[-1]:.4e}",
                    lr=f"{opt.param_groups[0]['lr']:.2e}"
                )
        # 结果保存
        if model_path is not None:
            torch.save(self.nerf.state_dict(), model_path)
        self.trained = True

    def _sample_rays_from_idx(self, idx: Tensor, num_sample, jittered=True):
        """
        根据输入的编号进行射线采样.

        Arguments
        ---------
            idx : Tensor, shape (ray_batch, )
                射线编号
            num_sample : int
                每条射线采样点数目
            jittered : bool
                是否启动抖动采样, 默认为 True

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
        if jittered:
            t = (torch.arange(num_sample, device=self.device)[None, :] +
                torch.rand(len(idx), num_sample, device=self.device)) / num_sample
        else:
            t = torch.arange(num_sample, device=self.device)[None, :] / num_sample
        # 坐标计算
        rays = src[:, None, :] + (det - src)[:, None, :] * t[:, :, None]
        return rays

    def train(
            self,
            args_path=None,
            model_path=None,
            config_path=None,
            nerf_origin=None,
            tv=None,
            alpha=None,
            beta=None,
            log_interval=100,
        ):
        """
        用投影数据进行模型训练.

        Arguments
        ---------
            args_path : str
                训练参数读取路径, 为 None 则用默认值
            model_path : str
                网络模型参数保存位置, 为 None 则不保存
            config_path : str
                模型结构参数保存位置, 为 None 则不保存
            nerf_origin : NeRF
                用于辅助训练的先验 NeRF 结果
            tv, alpha, beta: float
                分别表示新图 TV 正则化, 差异图 TV 正则化, 差异图的均方值对 loss 的贡献
                默认为 None, 表示不含此类正则化
            log_interval : int
                每多少步回读一次 loss 并刷新进度条, 默认值为 100
        """
        if self.src_det_position is None or self.projection is None:
            raise RuntimeError("projection has not been loaded yet")
        # 读取训练参数配置
        cfg = TrainConfig(args_path)
        # 优化器设置
        opt = torch.optim.Adam(self.nerf.parameters(), lr=cfg.lrs[0])
        # 总投影线数目
        total_ray_num = self.projection.shape[0]
        # 记录每条射线的 loss
        ray_loss_buffer = torch.zeros(total_ray_num, device=self.device)
        # 进度条设置
        progress_bar = trange(cfg.epoch, desc="Training")
        # 逐步 loss 记录在 GPU 上, 每 log_interval 步批量回读一次, 避免每步同步
        loss_log = torch.empty(cfg.epoch, device=self.device)
        # 训练过程
        loss_list = []
        log_start = 0
        for step in progress_bar:
            # 获取当前的训练参数
            t = step / cfg.epoch
            phase = cfg.get_phase(t)
            lr = cfg.lr_schedule(t, phase)
            ray_batch = cfg.ray_batch_schedule(phase)
            num_sample = cfg.num_sample_schedule(phase)
            hard_ratio = cfg.hard_ratio_schedule(phase)
            ema_decay = cfg.ema_decay_schedule(phase)
            gamma = cfg.gamma_schedule(phase)
            # 更新学习率
            for param_group in opt.param_groups:
                param_group['lr'] = lr
            # 开始训练
            opt.zero_grad()
            # 重点采样与随机采样的射线数
            hard_num = int(ray_batch * hard_ratio)
            uniform_num = ray_batch - hard_num
            # 随机采样
            idx_uniform = torch.randint(0, total_ray_num, (uniform_num,), device=self.device)
            if hard_num > 0:
                # 采样概率
                prob = ray_loss_buffer ** gamma
                prob = prob / prob.sum()
                # 重点采样
                idx_hard = torch.multinomial(prob, hard_num, replacement=True)
                idx = torch.cat([idx_uniform, idx_hard], dim=0)
            else:
                idx = idx_uniform
            # 投影选取
            proj_batch = self.projection[idx]
            # 射线采样点生成
            rays_batch = self._sample_rays_from_idx(idx, num_sample)
            # 前向投影
            pts = rays_batch.view(ray_batch * num_sample, -1)
            mu = self.nerf(pts).view(ray_batch, num_sample)
            if nerf_origin is not None and beta:
                with torch.no_grad():
                    mu_0 = nerf_origin(pts).view(ray_batch, num_sample)
                delta = mu - mu_0
            proj_pred = mu.mean(dim=1)
            # 损失计算
            ray_loss = (proj_pred - proj_batch).abs()
            loss = F.mse_loss(proj_pred, proj_batch)
            if tv:
                loss_tv = tv_reg_fd(self.nerf, weight=tv)
                loss = loss + loss_tv
            if nerf_origin is not None and alpha:
                if step > 0:
                    loss_alpha = minus_tv_reg_fd(self.nerf, nerf_origin, weight=alpha)
                    loss = loss + loss_alpha
            if nerf_origin is not None and beta:
                loss_beta = beta * (delta**2).mean()
                loss = loss + loss_beta
            # 更新每条射线的 loss
            with torch.no_grad():
                ray_loss_buffer[idx] = (
                    ema_decay * ray_loss_buffer[idx]
                    + (1 - ema_decay) * ray_loss
                )
            # 反向传播
            loss.backward()
            opt.step()
            loss_log[step] = loss.detach()
            # 每 log_interval 步回读一次 loss 并刷新显示
            if step % log_interval == log_interval - 1 or step == cfg.epoch - 1:
                chunk = loss_log[log_start:step + 1].tolist()
                loss_list.extend(chunk)
                log_start = step + 1
                progress_bar.set_postfix(
                    loss=f"{chunk[-1]:.4e}",
                    lr=f"{lr:.2e}",
                    phase=phase
                )
        # 结果保存
        if model_path is not None:
            torch.save(self.nerf.state_dict(), model_path)
        if config_path is not None:
            self.save_config(
                config_path, loss_list,
                cfg.get_config() | {
                    "model_path": model_path or ""
                })
        self.trained = True

    def train_delta(
        self,
        nerf_model_origin,
        args_path=None,
        model_path=None,
        config_path=None,
        ray_batch=1024,
        num_sample=1024,
        threshold=None,
        add_loss=(1, 0),
        tv=None,
        alpha=None,
        beta=None,
        neg=None,
        log_interval=100,
    ):
        """
        用投影数据进行模型训练, 得到与 nerf_model_origin 的差异图.

        Arguments
        ---------
            nerf_model_origin : NeRFModel
                用于辅助训练的先验 NeRF 模型
            args_path : str
                训练参数读取路径, 默认为 None, 表示用默认值
            model_path, config_path : str
                网络模型参数与模型结构参数的保存位置, 默认为 None, 表示不保存
            ray_batch, num_sample, threshold : int, int, float
                compute_ray_loss 方法的参数
            add_loss : tuple[float, float]
                表示使用 add 模式与使用 loss 模式在一组训练中各自进行的轮数
            tv, alpha, beta, neg: float
                分别表示新图 TV 正则化, 差异图 TV 正则化, 差异图的均方值, 新图的负值对 loss 的贡献
                默认为 None, 表示不含此类正则化
            log_interval : int
                每多少步回读一次 loss 并刷新进度条, 默认值为 100
        """
        # 计算 projection_loss
        _, ray_loss = nerf_model_origin.compute_ray_loss(
            ray_batch, num_sample, threshold
        )
        projection_loss = - ray_loss
        # 读取训练参数配置
        cfg = TrainConfig(args_path)
        # 优化器设置
        opt = torch.optim.Adam(self.nerf.parameters(), lr=cfg.lrs[0])
        # 总投影线数目
        total_ray_num = self.projection.shape[0]
        # 记录每条射线的 loss
        ray_loss_buffer_add = torch.zeros(total_ray_num, device=self.device)
        ray_loss_buffer_loss = torch.zeros(total_ray_num, device=self.device)
        # 进度条设置
        progress_bar = trange(cfg.epoch, desc="Training")
        # 逐步 loss 记录在 GPU 上, 每 log_interval 步批量回读一次, 避免每步同步
        loss_log = torch.empty(cfg.epoch, device=self.device)
        # 训练过程
        loss_list = []
        log_start = 0
        for step in progress_bar:
            # 获取当前的训练参数
            t = step / cfg.epoch
            phase = cfg.get_phase(t)
            lr = cfg.lr_schedule(t, phase)
            ray_batch = cfg.ray_batch_schedule(phase)
            num_sample = cfg.num_sample_schedule(phase)
            hard_ratio = cfg.hard_ratio_schedule(phase)
            ema_decay = cfg.ema_decay_schedule(phase)
            gamma = cfg.gamma_schedule(phase)
            # 更新学习率
            for param_group in opt.param_groups:
                param_group['lr'] = lr
            # 模式分块
            total_step = add_loss[0] + add_loss[1]
            add_step = add_loss[0]
            is_add = step % total_step < add_step
            # 开始训练
            opt.zero_grad()
            # 重点采样与随机采样的射线数
            hard_num = int(ray_batch * hard_ratio)
            uniform_num = ray_batch - hard_num
            # 随机采样
            idx_uniform = torch.randint(0, total_ray_num, (uniform_num,), device=self.device)
            if hard_num > 0:
                # 采样概率
                if is_add:  # add 模式
                    prob = ray_loss_buffer_add ** gamma
                else:  # loss 模式
                    prob = ray_loss_buffer_loss ** gamma
                prob = prob / prob.sum()
                # 重点采样
                idx_hard = torch.multinomial(prob, hard_num, replacement=True)
                idx = torch.cat([idx_uniform, idx_hard], dim=0)
            else:
                idx = idx_uniform
            # 投影选取
            if is_add:  # add 模式
                proj_batch = self.projection[idx]
            else:  # loss 模式
                proj_batch = projection_loss[idx]
            # 射线采样点生成
            rays_batch = self._sample_rays_from_idx(idx, num_sample)
            # 前向投影
            pts = rays_batch.view(ray_batch * num_sample, -1)
            delta = self.nerf(pts).view(ray_batch, num_sample)
            with torch.no_grad():
                mu_0 = nerf_model_origin.nerf(pts).view(ray_batch, num_sample)
            mu = mu_0 + delta
            if is_add:  # add 模式
                proj_pred = mu.mean(dim=1)
            else:  # loss 模式
                proj_pred = delta.mean(dim=1)
            # 损失计算
            ray_loss = (proj_pred - proj_batch).abs()
            loss = F.mse_loss(proj_pred, proj_batch)
            if tv:
                loss_tv = plus_tv_reg_fd(self.nerf, nerf_model_origin.nerf, weight=tv)
                loss = loss + loss_tv
            if alpha:
                loss_alpha = tv_reg_fd(self.nerf, weight=alpha)
                loss = loss + loss_alpha
            if beta:
                loss_beta = beta * (delta**2).mean()
                loss = loss + loss_beta
            if neg:
                loss_neg = neg * torch.relu(- mu).mean()
                loss = loss + loss_neg
            # 更新每条射线的 loss
            with torch.no_grad():
                if is_add:  # add 模式
                    ray_loss_buffer_add[idx] = (
                        ema_decay * ray_loss_buffer_add[idx]
                        + (1 - ema_decay) * ray_loss
                    )
                else:  # loss 模式
                    ray_loss_buffer_loss[idx] = (
                        ema_decay * ray_loss_buffer_loss[idx]
                        + (1 - ema_decay) * ray_loss
                    )
            # 反向传播
            loss.backward()
            opt.step()
            loss_log[step] = loss.detach()
            # 每 log_interval 步回读一次 loss 并刷新显示
            if step % log_interval == log_interval - 1 or step == cfg.epoch - 1:
                chunk = loss_log[log_start:step + 1].tolist()
                loss_list.extend(chunk)
                log_start = step + 1
                progress_bar.set_postfix(
                    loss=f"{chunk[-1]:.4e}",
                    lr=f"{lr:.2e}",
                    phase=phase
                )
        # 结果保存
        if model_path is not None:
            torch.save(self.nerf.state_dict(), model_path)
        if config_path is not None:
            self.save_config(
                config_path, loss_list,
                cfg.get_config() | {
                    "model_path": model_path or ""
                })
        self.trained = True

    def compute_ray_loss(self, ray_batch=1024, num_sample=1024, threshold=None):
        """
        计算每个射线的投影 loss, 并筛选出绝对值大于 threshold 的部分.

        Arguments
        ---------
            ray_batch : int
                每轮选取射线数目
            num_sample : int
                每条射线采样点数目
            threshold : float | None
                筛选射线 loss 的绝对值的阈值, 若为 None 则表示无阈值

        Returns
        -------
            src_det_position : Tensor, shape (m, 2*dim)
                筛选后的源与探测器的坐标
            loss : Tensor, shape (m,)
                筛选后的射线 loss
        """
        # 总投影线数目
        total_ray_num = self.projection.shape[0]
        # 结果记录
        if threshold:
            src_det_position_list = []
        loss_list = []
        # 遍历所有射线
        with torch.no_grad():
            for start in trange(0, total_ray_num, ray_batch, desc="Computing ray loss"):
                # 按序选取射线
                end = min(start + ray_batch, total_ray_num)
                idx = torch.arange(start, end, device=self.device)
                proj_batch = self.projection[idx]
                # 射线采样点生成
                rays_batch = self._sample_rays_from_idx(idx, num_sample, False)
                # 前向投影
                pts = rays_batch.view(len(idx) * num_sample, -1)
                mu = self.nerf(pts).view(len(idx), num_sample)
                proj_pred = mu.mean(dim=1)
                # 损失计算
                loss_per_ray = proj_pred - proj_batch
                if threshold:
                    # 筛选 loss 绝对值超过阈值的射线
                    ray_mask = loss_per_ray.abs() > threshold
                    if ray_mask.sum() == 0:
                        continue
                    src_det_position_list.append((self.src_det_position[idx])[ray_mask])
                    loss_list.append(loss_per_ray[ray_mask])
                else:
                    loss_list.append(loss_per_ray)
        # 拼接所有数据
        if threshold:
            src_det_position = torch.cat(src_det_position_list, dim=0)
        else:
            src_det_position = self.src_det_position
        loss = torch.cat(loss_list, dim=0)
        return src_det_position, loss

    def reconstruct(self, recon_shape, batch=65536):
        """
        重建图像, 使用训练好的 NeRF 模型, 若未训练则使用默认参数训练.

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

    def _write_dict_to_h5(self, group: h5py.Group, d: dict):
        "递归地将字典写入 HDF5 文件"
        for k, v in d.items():
            if isinstance(v, dict):
                sub = group.create_group(k)
                self._write_dict_to_h5(sub, v)
            else:
                group.attrs[k] = v

    def save_config(self, path, loss: list, train_kwargs: dict):
        """
        保存模型参数与训练过程的信息

        Arguments
        ---------
            path : str
                保存路径
            loss : list
                训练过程中的 loss 列表
            train_kwargs : dict
                训练参数
        """
        with h5py.File(path, "w") as f:
            # 模型参数
            g_model = f.create_group("model")
            self._write_dict_to_h5(g_model, self.nerf.get_config())
            # 训练参数
            g_train = f.create_group("train")
            self._write_dict_to_h5(g_train, train_kwargs)
            # loss
            g_train.create_dataset("loss", data=np.array(loss))
