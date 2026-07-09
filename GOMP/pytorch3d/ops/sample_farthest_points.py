import torch


def sample_farthest_points(points, lengths=None, K=50, random_start_point=False):
    b, n, c = points.shape
    if isinstance(K, torch.Tensor):
        k_val = int(K.max().item())
    else:
        k_val = int(K)
    device = points.device
    idx = torch.zeros((b, k_val), dtype=torch.long, device=device)
    farthest = torch.randint(0, n, (b,), device=device) if random_start_point else torch.zeros((b,), dtype=torch.long, device=device)
    distances = torch.full((b, n), float("inf"), device=device, dtype=points.dtype)
    batch = torch.arange(b, device=device)

    for i in range(k_val):
        idx[:, i] = farthest
        centroid = points[batch, farthest].view(b, 1, c)
        dist = ((points - centroid) ** 2).sum(-1)
        distances = torch.minimum(distances, dist)
        farthest = distances.max(-1).indices

    return points[batch[:, None], idx], idx
