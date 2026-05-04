"正则化函数"

import torch

from nerf.utils.finite_diff import grad_fd

def tv_reg(nerf, device, num_sample=512, weight=1.0, eps=1e-6):
    "TV 正则化"
    points = torch.rand(num_sample, 2, device=device)
    points.requires_grad_(True)
    mu = nerf(points)
    grads = torch.autograd.grad(mu.sum(), points, create_graph=True)[0]
    tv = torch.sqrt((grads**2).sum(dim=1) + eps)
    return weight * tv.mean()

def tv_reg_fd(nerf, device, dl=1e-4, num_sample=512, weight=1.0, eps=1e-6):
    "有限差分法的 TV 正则化"
    points = torch.rand(num_sample, 2, device=device)
    grads = grad_fd(nerf, points, dl)
    tv = torch.sqrt((grads**2).sum(dim=1) + eps)
    return weight * tv.mean()
