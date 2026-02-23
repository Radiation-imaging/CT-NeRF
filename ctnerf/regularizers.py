"正则化函数"

import torch

def tv_reg(nerf, device, num_sample=512, weight=1.0, eps=1e-6):
    "TV 正则化"
    points = torch.rand(num_sample, 2, device=device) * 2 - 1
    points.requires_grad_(True)
    mu = nerf(points)
    grads = torch.autograd.grad(mu.sum(), points, create_graph=True)[0]
    tv = torch.sqrt(grads[:,0]**2 + grads[:,1]**2 + eps)
    return weight * tv.mean()
