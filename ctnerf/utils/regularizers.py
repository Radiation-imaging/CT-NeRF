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

def contrast_reg(nerf1, nerf2, num_sample=512, weight=1.0, eps=1e-6):
    "对照正则化"
    points = torch.rand(num_sample, nerf1.dim, device=nerf2.device)
    points.requires_grad_(True)
    mu1 = nerf1(points)
    mu2 = nerf2(points)
    # 分别计算两个模型的梯度
    grad1 = torch.autograd.grad(mu1.sum(), points, create_graph=False)[0]
    grad2 = torch.autograd.grad(mu2.sum(), points, create_graph=True)[0]
    g1 = torch.sqrt((grad1**2).sum(dim=1) + eps).detach()
    g2 = torch.sqrt((grad2**2).sum(dim=1) + eps)
    # 惩罚 g1 != 0 而 mu2 != 0 且 g2 == 0 的情况
    loss = mu2.abs() * torch.relu(g1 - g2)
    return weight * loss.mean()

def contrast_reg_fd(nerf1, nerf2, dl=1e-4, num_sample=512, weight=1.0, eps=1e-6):
    "有限差分法的对照正则化"
    points = torch.rand(num_sample, nerf1.dim, device=nerf2.device)
    mu2 = nerf2(points)
    # 分别计算两个模型的梯度
    with torch.no_grad():
        grads1 = grad_fd(nerf1, points, dl)
        g1 = torch.sqrt((grads1**2).sum(dim=1) + eps)
    grads2 = grad_fd(nerf2, points, dl)
    g2 = torch.sqrt((grads2**2).sum(dim=1) + eps)
    # 惩罚 g1 != 0 而 mu2 != 0 且 g2 == 0 的情况
    loss = mu2.abs() * torch.relu(g1 - g2)
    return weight * loss.mean()
