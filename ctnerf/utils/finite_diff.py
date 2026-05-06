"有限差分法下的算子"

import torch

def grad_fd(f, points: torch.Tensor, dl=1e-4):
    "使用中心差分来计算梯度"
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
