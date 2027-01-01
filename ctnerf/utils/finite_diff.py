"""
有限差分法下的算子模块.

该模块提供有限差分法计算梯度的函数, 用于计算 NeRF 模型的梯度.

Functions
---------
grad_fd
    使用中心差分来计算梯度
minus_grad_fd
    使用中心差分来计算两个模型之差的梯度
plus_grad_fd
    使用中心差分来计算两个模型之和的梯度
"""

import torch


def _fd_stack(points: torch.Tensor, dl: float) -> torch.Tensor:
    """
    构造中心差分的正负扰动点堆叠.

    Arguments
    ---------
        points : Tensor, shape (N, dim)
            采样点
        dl : float
            差分步长

    Returns
    -------
        pts : Tensor, shape (2*dim, N, dim)
            边界 clamp 后的全部扰动点,
            第 2d 行为 +dl * e_d 扰动, 第 2d + 1 行为 -dl * e_d 扰动
    """
    dim = points.shape[1]
    offset = torch.zeros(2 * dim, 1, dim, device=points.device)
    for d in range(dim):
        offset[2 * d, 0, d] = dl
        offset[2 * d + 1, 0, d] = -dl
    return (points.unsqueeze(0) + offset).clamp_(0.0, 1.0)


def _fd_diff(pts: torch.Tensor) -> torch.Tensor:
    """
    从堆叠扰动点中提取各维的实际差分分母.

    Arguments
    ---------
        pts : Tensor, shape (2*dim, N, dim)
            扰动点堆叠

    Returns
    -------
        p_diff : Tensor, shape (dim, N)
            各维各采样点的差分分母
    """
    dim = pts.shape[0] // 2
    d_arange = torch.arange(dim, device=pts.device)
    return (pts[0::2] - pts[1::2])[d_arange, :, d_arange]


def grad_fd(f, points: torch.Tensor, dl=1e-4):
    """
    使用中心差分来计算梯度.

    Arguments
    ---------
        f : callable
            需要计算梯度的函数 (NeRF 模型)
        points : Tensor, shape (N, dim)
            采样点
        dl : float
            差分步长, 默认值为 1e-4

    Returns
    -------
        grads : Tensor, shape (N, dim)
            梯度
    """
    n, dim = points.shape
    # 全部扰动点堆叠为一次前向
    pts = _fd_stack(points, dl)
    f_all = f(pts.reshape(-1, dim)).reshape(2 * dim, n)
    # 中心差分
    p_diff = _fd_diff(pts)
    grads = (f_all[0::2] - f_all[1::2]) / p_diff
    return grads.T

def minus_grad_fd(f1, f2, points: torch.Tensor, dl=1e-4):
    """
    使用中心差分来计算两个模型之差的梯度.

    Arguments
    ---------
        f1, f2 : callable
            需要计算差的梯度的函数 (NeRF 模型), f2 视为常量
        points : Tensor, shape (N, dim)
            采样点
        dl : float
            差分步长, 默认值为 1e-4

    Returns
    -------
        grads : Tensor, shape (N, dim)
            梯度
    """
    n, dim = points.shape
    # 全部扰动点堆叠为一次前向
    pts = _fd_stack(points, dl)
    query = pts.reshape(-1, dim)
    f1_all = f1(query).reshape(2 * dim, n)
    with torch.no_grad():
        f2_all = f2(query).reshape(2 * dim, n)
    # 中心差分
    p_diff = _fd_diff(pts)
    grads = ((f1_all[0::2] - f2_all[0::2]) - (f1_all[1::2] - f2_all[1::2])) / p_diff
    return grads.T

def plus_grad_fd(f1, f2, points: torch.Tensor, dl=1e-4):
    """
    使用中心差分来计算两个模型之和的梯度.

    Arguments
    ---------
        f1, f2 : callable
            需要计算和的梯度的函数 (NeRF 模型)
        points : Tensor, shape (N, dim)
            采样点
        dl : float
            差分步长, 默认值为 1e-4

    Returns
    -------
        grads : Tensor, shape (N, dim)
            梯度
    """
    n, dim = points.shape
    # 全部扰动点堆叠为一次前向
    pts = _fd_stack(points, dl)
    query = pts.reshape(-1, dim)
    f1_all = f1(query).reshape(2 * dim, n)
    with torch.no_grad():
        f2_all = f2(query).reshape(2 * dim, n)
    # 中心差分
    p_diff = _fd_diff(pts)
    grads = ((f1_all[0::2] + f2_all[0::2]) - (f1_all[1::2] + f2_all[1::2])) / p_diff
    return grads.T
