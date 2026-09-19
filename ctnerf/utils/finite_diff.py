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
    _, dim = points.shape
    grads = []
    # 逐维度差分
    for d in range(dim):
        # 构造正负扰动
        offset = torch.zeros_like(points)
        offset[:, d] = dl
        p_plus = points + offset
        p_minus = points - offset
        # 边界处理
        p_plus = torch.clamp(p_plus, 0.0, 1.0)
        p_minus = torch.clamp(p_minus, 0.0, 1.0)
        p_diff = (p_plus - p_minus)[:, d]
        # 前向计算
        f_plus = f(p_plus).squeeze()
        f_minus = f(p_minus).squeeze()
        # 中心差分
        grad_d = (f_plus - f_minus) / p_diff
        grads.append(grad_d)
    grads = torch.stack(grads, dim=-1)
    return grads

def minus_grad_fd(f1, f2, points: torch.Tensor, dl=1e-4):
    """
    使用中心差分来计算两个模型之差的梯度.

    Arguments
    ---------
        f1, f2 : callable
            需要计算差的梯度的函数 (NeRF 模型)
        points : Tensor, shape (N, dim)
            采样点
        dl : float
            差分步长, 默认值为 1e-4

    Returns
    -------
        grads : Tensor, shape (N, dim)
            梯度
    """
    _, dim = points.shape
    grads = []
    # 逐维度差分
    for d in range(dim):
        # 构造正负扰动
        offset = torch.zeros_like(points)
        offset[:, d] = dl
        p_plus = points + offset
        p_minus = points - offset
        # 边界处理
        p_plus = torch.clamp(p_plus, 0.0, 1.0)
        p_minus = torch.clamp(p_minus, 0.0, 1.0)
        p_diff = (p_plus - p_minus)[:, d]
        # 前向计算
        f1_plus = f1(p_plus).squeeze()
        f1_minus = f1(p_minus).squeeze()
        f2_plus = f2(p_plus).squeeze()
        f2_minus = f2(p_minus).squeeze()
        f_plus = f1_plus - f2_plus
        f_minus = f1_minus - f2_minus
        # 中心差分
        grad_d = (f_plus - f_minus) / p_diff
        grads.append(grad_d)
    grads = torch.stack(grads, dim=-1)
    return grads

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
    _, dim = points.shape
    grads = []
    # 逐维度差分
    for d in range(dim):
        # 构造正负扰动
        offset = torch.zeros_like(points)
        offset[:, d] = dl
        p_plus = points + offset
        p_minus = points - offset
        # 边界处理
        p_plus = torch.clamp(p_plus, 0.0, 1.0)
        p_minus = torch.clamp(p_minus, 0.0, 1.0)
        p_diff = (p_plus - p_minus)[:, d]
        # 前向计算
        f1_plus = f1(p_plus).squeeze()
        f1_minus = f1(p_minus).squeeze()
        f2_plus = f2(p_plus).squeeze()
        f2_minus = f2(p_minus).squeeze()
        f_plus = f1_plus + f2_plus
        f_minus = f1_minus + f2_minus
        # 中心差分
        grad_d = (f_plus - f_minus) / p_diff
        grads.append(grad_d)
    grads = torch.stack(grads, dim=-1)
    return grads
