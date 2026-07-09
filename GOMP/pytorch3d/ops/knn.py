from collections import namedtuple

import torch

KNN = namedtuple("KNN", ["dists", "idx", "knn"])


def knn_points(p1, p2, lengths1=None, lengths2=None, K=1, return_nn=False, return_sorted=True, **kwargs):
    dists = torch.cdist(p1, p2, p=2) ** 2
    vals, idx = torch.topk(dists, k=K, dim=-1, largest=False, sorted=return_sorted)
    nn = knn_gather(p2, idx) if return_nn else None
    return KNN(vals, idx, nn)


def knn_gather(x, idx, lengths=None):
    # x: [B, N, C], idx: [B, M, K]
    b, _, c = x.shape
    _, m, k = idx.shape
    expanded = x[:, None, :, :].expand(b, m, -1, c)
    gather_idx = idx[..., None].expand(b, m, k, c)
    return torch.gather(expanded, 2, gather_idx)
