import torch


def chamfer_distance(x, y, **kwargs):
    d = torch.cdist(x, y, p=2) ** 2
    loss = d.min(dim=-1).values.mean() + d.min(dim=-2).values.mean()
    return loss, None
