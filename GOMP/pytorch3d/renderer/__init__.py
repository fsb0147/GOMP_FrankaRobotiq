import torch
import torch.nn.functional as F


def look_at_view_transform(eye, at=((0, 0, 0),), up=((0, 1, 0),), device=None):
    eye = torch.as_tensor(eye, dtype=torch.float32, device=device)
    at = torch.as_tensor(at, dtype=torch.float32, device=eye.device).expand_as(eye)
    up = torch.as_tensor(up, dtype=torch.float32, device=eye.device).expand_as(eye)

    z_axis = F.normalize(at - eye, dim=-1)
    x_axis = F.normalize(torch.cross(up, z_axis, dim=-1), dim=-1)
    y_axis = torch.cross(z_axis, x_axis, dim=-1)
    r = torch.stack((x_axis, y_axis, z_axis), dim=1)
    t = -torch.bmm(r, eye.unsqueeze(-1)).squeeze(-1)
    return r, t
