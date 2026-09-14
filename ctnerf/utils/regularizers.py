"正则化函数"

import torch

from ctnerf.utils.finite_diff import grad_fd, plus_grad_fd, minus_grad_fd

def tv_reg(nerf, num_sample=512, weight=1.0, eps=1e-6):
    "TV 正则化"
    points = torch.rand(num_sample, nerf.dim, device=nerf.device)
    points.requires_grad_(True)
    mu = nerf(points)
    grads = torch.autograd.grad(mu.sum(), points, create_graph=True)[0]
    if isinstance(weight, (int, float)):
        tv = weight * torch.sqrt((grads**2).sum(dim=1) + eps)
    else:
        direction = torch.tensor(weight, device=nerf.device).unsqueeze(0)
        tv = (grads * direction).sum(dim=1).abs()
    return tv.mean()

def tv_reg_fd(nerf, dl=1e-4, num_sample=512, weight=1.0, eps=1e-6):
    "有限差分法的 TV 正则化"
    points = torch.rand(num_sample, nerf.dim, device=nerf.device)
    grads = grad_fd(nerf, points, dl)
    if isinstance(weight, (int, float)):
        tv = weight * torch.sqrt((grads**2).sum(dim=1) + eps)
    else:
        direction = torch.tensor(weight, device=nerf.device).unsqueeze(0)
        tv = (grads * direction).sum(dim=1).abs()
    return tv.mean()

def plus_tv_reg_fd(nerf1, nerf2, dl=1e-4, num_sample=512, weight=1.0, eps=1e-6):
    "有限差分法的两个 NeRF 模型之和的 TV 正则化"
    points = torch.rand(num_sample, nerf1.dim, device=nerf1.device)
    grads = plus_grad_fd(nerf1, nerf2, points, dl)
    if isinstance(weight, (int, float)):
        tv = weight * torch.sqrt((grads**2).sum(dim=1) + eps)
    else:
        direction = torch.tensor(weight, device=nerf1.device).unsqueeze(0)
        tv = (grads * direction).sum(dim=1).abs()
    return tv.mean()

def minus_tv_reg_fd(nerf1, nerf2, dl=1e-4, num_sample=512, weight=1.0, eps=1e-6):
    "有限差分法的两个 NeRF 模型之差的 TV 正则化"
    points = torch.rand(num_sample, nerf1.dim, device=nerf1.device)
    grads = minus_grad_fd(nerf1, nerf2, points, dl)
    if isinstance(weight, (int, float)):
        tv = weight * torch.sqrt((grads**2).sum(dim=1) + eps)
    else:
        direction = torch.tensor(weight, device=nerf1.device).unsqueeze(0)
        tv = (grads * direction).sum(dim=1).abs()
    return tv.mean()
