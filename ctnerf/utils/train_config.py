"""
NeRF 训练参数配置模块.

该模块提供训练参数的配置管理, 支持从 CSV 文件读取分阶段训练参数.

Classes
-------
TrainConfig
    训练参数配置类
"""

import bisect
import csv



class TrainConfig():
    """
    NeRF 训练参数配置类.

    该类管理训练过程中的各项参数, 支持分阶段训练策略, 可从 CSV 文件读取配置.

    Attributes
    ----------
        epoch : int
            训练轮数
        phase_edges : list[float]
            阶段边界列表
        lrs : list[float]
            各阶段学习率
        ray_batches : list[int]
            各阶段射线批大小
        num_samples : list[int]
            各阶段采样点数
        hard_ratios : list[float]
            各阶段困难样本比例
        ema_decays : list[float]
            各阶段 EMA 衰减系数
        gammas : list[float]
            各阶段 gamma 值
    """

    def __init__(self, args_path=None):
        """
        构造训练参数配置.

        Arguments
        ---------
            args_path : str
                训练参数 CSV 文件路径, 为 None 则使用默认值
        """
        # 读取 CSV 文件
        if args_path is not None:
            self.epoch = None
            self.phase_edges = []
            self.lrs = []
            self.ray_batches = []
            self.num_samples = []
            self.hard_ratios = []
            self.ema_decays = []
            self.gammas = []
            with open(args_path, 'r', encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader):
                    if i == 0:
                        # 读取训练轮数
                        self.epoch = int(row['epoch'])
                        # 读取每阶段参数
                        self.phase_edges.append(float(row['phase_edge']))
                        self.lrs.append(float(row['lr']))
                        self.ray_batches.append(int(row['ray_batch']))
                        self.num_samples.append(int(row['num_sample']))
                        self.hard_ratios.append(float(row['hard_ratio']))
                        self.ema_decays.append(float(row['ema_decay']))
                        self.gammas.append(float(row['gamma']))
                    else:
                        # 读取每阶段参数, 如果没有更新则用上一步的值
                        phase_edge = row['phase_edge']
                        if phase_edge in (None, ''):
                            self.phase_edges.append(self.phase_edges[-1])
                        else:
                            self.phase_edges.append(float(phase_edge))
                        lr = row['lr']
                        if lr in (None, ''):
                            self.lrs.append(self.lrs[-1])
                        else:
                            self.lrs.append(float(lr))
                        ray_batch = row['ray_batch']
                        if ray_batch in (None, ''):
                            self.ray_batches.append(self.ray_batches[-1])
                        else:
                            self.ray_batches.append(int(ray_batch))
                        num_sample = row['num_sample']
                        if num_sample in (None, ''):
                            self.num_samples.append(self.num_samples[-1])
                        else:
                            self.num_samples.append(int(num_sample))
                        hard_ratio = row['hard_ratio']
                        if hard_ratio in (None, ''):
                            self.hard_ratios.append(self.hard_ratios[-1])
                        else:
                            self.hard_ratios.append(float(hard_ratio))
                        ema_decay = row['ema_decay']
                        if ema_decay in (None, ''):
                            self.ema_decays.append(self.ema_decays[-1])
                        else:
                            self.ema_decays.append(float(ema_decay))
                        gamma = row['gamma']
                        if gamma in (None, ''):
                            self.gammas.append(self.gammas[-1])
                        else:
                            self.gammas.append(float(gamma))
            assert self.phase_edges[-1] == 1.0, "the last phase_edge must be 1.0"
        # 默认值
        else:
            self.epoch = 10000
            self.phase_edges = [0.0, 1.0]
            self.lrs = [1e-3, 1e-4]
            self.ray_batches = [256, 256]
            self.num_samples = [256, 256]
            self.hard_ratios = [0.0, 0.0]
            self.ema_decays = [0.9, 0.9]
            self.gammas = [2.0, 2.0]

    def get_phase(self, t):
        "获取当前所处的阶段"
        return bisect.bisect_right(self.phase_edges, t)

    def lr_schedule(self, t, phase):
        "获取当前的 learning_rate"
        t_strat = self.phase_edges[phase - 1]
        t_end = self.phase_edges[phase]
        lr_start = self.lrs[phase - 1]
        lr_end = self.lrs[phase]
        return lr_start * ((lr_end / lr_start) ** ((t - t_strat) / (t_end - t_strat)))

    def ray_batch_schedule(self, phase):
        "获取当前的 ray_batch"
        return self.ray_batches[phase - 1]

    def num_sample_schedule(self, phase):
        "获取当前的 num_sample"
        return self.num_samples[phase - 1]

    def hard_ratio_schedule(self, phase):
        "获取当前对大 loss 射线的重视比例"
        return self.hard_ratios[phase - 1]

    def ema_decay_schedule(self, phase):
        "获取当前的 ema_decay"
        return self.ema_decays[phase - 1]

    def gamma_schedule(self, phase):
        "获取当前的 gamma"
        return self.gammas[phase - 1]

    def get_config(self) -> dict:
        "获取训练参数"
        return {
            "epoch": self.epoch,
            "phase_edges": self.phase_edges,
            "lrs": self.lrs,
            "ray_batches": self.ray_batches,
            "num_samples": self.num_samples,
            "hard_ratios": self.hard_ratios,
            "ema_decays": self.ema_decays,
            "gammas": self.gammas
        }
