#!/usr/bin/env python3

import math
import einops
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC
from os import PathLike
from pathlib import Path
from einops import rearrange
from dataclasses import dataclass, fields, replace, field
from typing import Tuple, Dict, Optional, Union, Any, Dict, Callable, Iterable, Mapping, List

from transformers.activations import ACT2FN
from flash_attn.flash_attention import FlashMHA, FlashAttention

from pytorch3d.loss import chamfer_distance
from pytorch3d.ops.knn import knn_points, knn_gather
from pytorch3d.ops.sample_farthest_points import sample_farthest_points

# from torchsummary import summary

ConfigBase = object


def attention(q: th.Tensor,
              k: th.Tensor,
              v: th.Tensor,
              aux: Optional[Dict[str, th.Tensor]] = None,
              key_padding_mask: Optional[th.Tensor] = None) -> th.Tensor:
    """
    Args:
        q: (b,#q,dk)
        k: (b,#k,dk)
        v: (b,#k,dv)
    """
    # attention(Q,K,V) = softmax(Q@K.T/sqrt(d_k))@V
    scale: float = 1.0 / math.sqrt(q.shape[-1])
    dots = th.einsum('...qd,...kd->...qk', q, k)
    if key_padding_mask is not None:
        dots.masked_fill_(key_padding_mask[..., None, :], float('-inf'))
    # (a-b) = a.a b.b a.b
    attn = th.softmax(dots * scale, dim=-1)
    if aux is not None:
        aux['attn'] = attn
    outs = th.einsum('...qk,...kv->...qv', attn, v)
    return outs


def transfer(model: nn.Module,
             state_dict: Union[str, Dict[str, th.Tensor]],
             prefix_map: Optional[Dict[str, str]] = None,
             substrs: Optional[Iterable[str]] = None,
             strict: bool = False,
             freeze: bool = False,
             verbose: bool = False):
    """
    transfer weights to model from state_dict, optionally
    rewriting weight named according to `prefix_map`.
    Furthermore, it is possible to filter the entries in
    `state_dict` according to membership in`substrs`.
    """

    if not isinstance(state_dict, Mapping):
        # assume `state_dict` is a path
        state_dict = th.load(state_dict)
    print('keys', list(state_dict.keys()))

    if prefix_map is None:
        prefix_map = {}

    def _replace_prefix(s: str, p: Dict[str, str]):
        for src, dst in p.items():
            if not s.startswith(src):
                continue
            s = dst + s[len(src):]
        return s

    renamed_state_dict = {_replace_prefix(k, prefix_map): v for (k, v) in state_dict.items()}

    if substrs is not None:
        # filter by substrs
        renamed_state_dict = {k: v for (k, v) in renamed_state_dict.items() if any(s in k for s in substrs)}

    if verbose:
        source_keys = list(renamed_state_dict.keys())
        target_keys = [k for (k, v) in model.named_parameters()]
        update_keys = set(source_keys).intersection(target_keys)
        print(F'source = {source_keys}')
        print(F'target = {target_keys}')
        print(F'update = {update_keys}')
    out = model.load_state_dict(renamed_state_dict, strict)
    if freeze:
        for k, v in model.named_parameters():
            if k in out.missing_keys:
                continue
            if k in out.unexpected_keys:
                continue
            v.requires_grad_(False)
            # v.eval()
    return out


def last_ckpt(root: Union[str, PathLike, Path], pattern: str = '*.ckpt', key: Callable[[Path], Any] = None):

    # By default, sort by file modification time.
    if key is None:
        lambda f: f.stat().st_mtime

    path = Path(root)
    if path.is_file():
        return path

    try:
        last_ckpt = max(path.rglob(pattern), key=key)
    except ValueError:
        # Fallback to huggingface
        from huggingface_hub import hf_hub_download
        repo_id, ckpt_name = str(root).split(':', maxsplit=1)
        last_ckpt = hf_hub_download(repo_id, ckpt_name)

    return last_ckpt


def get_num_frequencies_nyquist(num_samples: int) -> int:
    """
    Get the number of octaves under the nyquist frequency.

    How this function works:

    Let N = num_samples.
    * In a span of (-1.0, +1.0), period = 2.0
    * So, sample frequency (f_s) =  N / 2.0
    * So, nyquist frequency = 1/2 * f_s = N / 4.0
    * So max_freq = max_{k} (2^{k} <= N / 4.0)
    * --> k <= log2(N / 4.0)
    * --> k <= log2(N) - 2

    Args:
        resolution: number of samples in a span of (-1, +1).
    """
    return np.floor(np.log2(num_samples) - 2).astype(np.int32)


def get_activation_function(act_cls: str) -> nn.Module:
    if not isinstance(act_cls, str):
        return act_cls
    act_cls = act_cls.lower()
    if act_cls == 'tanh':
        out = nn.Tanh
    elif act_cls == 'relu':
        out = nn.ReLU
    elif act_cls == 'lrelu':
        out = nn.LeakyReLU
    elif act_cls == 'elu':
        out = nn.ELU
    elif act_cls == 'relu6':
        out = nn.ReLU6
    elif act_cls == 'gelu':
        out = nn.GELU
    elif act_cls == 'selu':
        out = nn.SELU
    elif act_cls == 'frelu6':
        out = FlipFlopReLU6
    elif act_cls == 'none':
        out = nn.Identity
    else:
        raise KeyError(F'Unknown act_cls={act_cls}')
    return out


def merge_shapes(*dims) -> Tuple[int, ...]:
    """
    Concatenate multiple dims into one.
    Args:
        dims: either an int or a list of ints.
    Returns:
        concatenated dims.
    """
    out: List[int] = []
    for d in dims:
        if isinstance(d, Iterable):
            out.extend(d)
        else:
            out.append(d)
    return tuple(out)


def recursive_replace_str(src: dataclass, key: str, value: Any):
    """ replace() support for x.y = z """
    keys = key.split('.', maxsplit=1)
    if len(keys) == 1:
        try:
            return replace(src, **{key: value})
        except Exception:
            print(F'replace failed for key={key}')
            raise
    replaced = recursive_replace_str(getattr(src, keys[0]), keys[1], value)
    return replace(src, **{keys[0]: replaced})


def recursive_replace_map(src: dataclass, entries: Mapping[str, Any]):
    out = src
    for k, v in entries.items():
        out = recursive_replace_str(out, k, v)
    return out


def _knn_gather(x: th.Tensor, i: th.Tensor):
    """
    x: [..., P, D] point cloud
    i: [..., P, K] K indices per each point, for each index along P
    """

    # [bpd], [bpk]
    # [b1pd], [bpk1]
    return th.take_along_dim(x[..., None, :, :], i[..., None], dim=-2)


def _get_overlap_patch_params(num_points: int, patch_size: int, ratio_bound: Tuple[float, float] = (1.25, 1.75)):
    num_points: int = 512
    patch_size: int = 32
    num_patch: int = num_points // patch_size
    # target_ratio: float = 1.5
    # ratio_bound: float = [1.25, 1.75]
    # target_ratio: float = 1.5
    num_patch = num_points // patch_size
    true_patch_size = np.arange(np.ceil(patch_size * ratio_bound[0]), np.floor(patch_size * ratio_bound[1]))
    stride = np.round((num_points - true_patch_size) / (num_patch - 1))
    true_num_point = (num_patch - 1) * stride + true_patch_size
    index = np.argwhere(num_points == true_num_point).ravel()
    if len(index) > 0:
        index = index[0]
    sol_tps = true_patch_size[index]
    # FIXME: hardcoded `3` as the cloud dimension
    sol_str = 3 * stride[index]
    return (int(sol_tps), int(sol_str))


def normalize(x: th.Tensor,
              in_place: bool = False,
              iso: bool = True,
              diag: bool = True,
              aux: Optional[Dict[str, th.Tensor]] = None,
              center: Optional[th.Tensor] = None,
              radius: Optional[th.Tensor] = None,
              scale: Optional[Tuple[float, float]] = None):
    if (center is None) or (radius is None):
        bmin = x.min(dim=-2, keepdim=True).values
        bmax = x.max(dim=-2, keepdim=True).values

    if center is None:
        center = 0.5 * (bmin + bmax)

    if radius is None:
        if diag:
            radius = (th.linalg.norm(x - center, dim=-1, keepdim=True).max(dim=-2, keepdim=True).values)
        else:
            radius = 0.5 * (bmax - bmin)
            # Isotropic scaling
            if iso:
                radius[...] = radius.max(dim=-1, keepdim=True).values

    if scale is not None:
        radius *= th.empty_like(radius).uniform_(scale[0], scale[1])

    if aux is not None:
        aux['center'] = center
        aux['radius'] = radius

    if in_place:
        return x.sub_(center).div_(radius)
    else:
        return x.sub(center).div_(radius)


def get_pos_enc_module(pos_embed_type: str, out_channels: int, in_channels: int = 3):
    if pos_embed_type == 'nerf':
        # FIXME: hardcoded pos_embed dimensions
        # Probably will break for most cases ...
        return PosEncodingNeRF(in_channels, num_frequencies=32, cat_input=False)
    elif pos_embed_type == 'sine':
        return PosEncodingSine(in_channels, out_channels - in_channels)
    elif pos_embed_type == 'linear':
        return PosEncodingLinear(in_channels, out_channels - in_channels)
    elif pos_embed_type == 'mlp':
        return PosEncodingMLP(in_channels, out_channels - in_channels, dim_hidden=[128])
    raise ValueError(F'Unknown pos_embed_type={pos_embed_type}')


def get_group_module_v2(patch_type: str, patch_size: int, recenter: bool = False, FPS_random_start_point: bool = False):
    """
    Return V2 modules which are slightly more ergonomic to use.
    """
    if patch_type == 'hilbert':
        return GroupHilbertV2(patch_size, recenter)
    elif patch_type == 'fps':
        return GroupFPSV2(patch_size, recenter, FPS_random_start_point)
    raise KeyError(F'Unknown patch_type={patch_type}')


def get_group_module(patch_type: str, patch_size: int, patch_overlap: float, FPS_random_start_point: bool = False):
    if patch_type == 'hilbert':
        sort = SpatialSort(th.jit.script(HilbertCode()))
        if patch_overlap != 1.0:
            # FIXME: hardcoded `512`, `(1.25, 1.75)`
            params = _get_overlap_patch_params(512, patch_size, (1.25, 1.75))
            true_patch_size, patch_stride = params
        else:
            true_patch_size = patch_size
            patch_stride = patch_size
        group = GroupHilbert(patch_size, patch_overlap, true_patch_size)
    elif patch_type == 'fps':
        true_patch_size = int(patch_overlap * patch_size)
        sort = None
        patch_stride = None
        group = GroupFPS(patch_size, true_patch_size, random_start_point=FPS_random_start_point)
    return (sort, group, true_patch_size, patch_stride)


def get_patch_module(patch_type: str,
                     embed_size: int,
                     patch_size: Optional[int] = None,
                     sort_mlp: bool = False,
                     pre_ln_bias: bool = False):
    if patch_type == 'cnn':
        return ConvPatchEncoder(embed_size)
    elif patch_type == 'mlp':
        return MLPPatchEncoder(MLPPatchEncoder.Config(sort=sort_mlp, pre_ln_bias=pre_ln_bias), patch_size, embed_size)
    elif patch_type == 'knn':
        return KNNPatchEncoder(patch_size, embed_size)
    elif patch_type == 'minipn':
        return MiniPNPatchEncoder(embed_size)
    raise ValueError(F'Unknown patch_type={patch_type}')


class FeatureBase(ABC):

    @dataclass
    class Config(ConfigBase):
        dim_in: Tuple[int, ...] = ()
        dim_out: int = -1


class MultiHeadLinear(nn.Module):
    """
    Linear layer with multiple "heads".

    1. Supports multi-head output.
    2. Supports arbitrary input sizes.
    """

    def __init__(self, dim_in: int, num_head: int, dim_head: int, unbind: bool = False, *args, **kwds):
        super().__init__()
        self.linear = nn.Linear(dim_in, num_head * dim_head, *args, **kwds)
        self.h = num_head
        self.d = dim_head
        self.unbind = unbind

    def extra_repr(self):
        return F'head: {self.h}'

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Args:
            x: (..., d_x)
        Returns:
            y: (..., h, d_h)
        """
        s = x.shape

        # Apply Linear() on last axis.
        x = x.reshape(-1, x.shape[-1])
        y = self.linear(x)
        y = y.reshape(*s[:-1], self.h, self.d)
        if self.unbind:
            y = y.unbind(dim=-2)
        return y


class FlipFlopReLU6(nn.Module):
    """
    ReLU6, except half of the channels are clamped to (-6~0),
    the other half is clamped to (0~+6).
    """

    def __init__(self, inplace: bool = False):
        super().__init__()
        self.inplace = inplace
        self.neg = nn.modules.activation.Hardtanh(-6.0, 0.0, inplace=inplace)
        self.pos = nn.modules.activation.Hardtanh(0.0, 6.0, inplace=inplace)

    def forward(self, x: th.Tensor):
        p, n = th.chunk(x, 2, dim=-1)
        p = self.pos(p)
        n = self.neg(n)
        if self.inplace:
            return x.mul_(2.0)
        else:
            return 2.0 * th.cat([p, n], dim=-1)


class PosEncodingNeRF(nn.Module):
    """
    NeRF-style positional encoding.
    [Mildenhall et al. 2020].

    Computes the positional encoding for the
    normalized coordinate input in range (-1.0, +1.0).
    """

    def __init__(self,
                 dim_in: int,
                 num_frequencies: Optional[int] = None,
                 num_samples: Optional[int] = None,
                 flatten: bool = True,
                 cat_input: bool = True):
        """
        Args:
            dim_in: dimensionality of coordinate input.
            num_frequencies: Number of higher-frequency elements.
            num_samples: Fallback computation of number of frequencies.
            flatten: If true, flatten positional encoding to one channel.
        """
        super().__init__()

        self.dim_in = dim_in

        # Compute or retrieve the number of frequency elements.
        if num_frequencies is None:
            assert (num_samples is not None)
            num_frequencies = get_num_frequencies_nyquist(num_samples)
        self.num_frequencies = num_frequencies
        self.cat_input = cat_input

        # Compute the output dimensions, which is the
        # sin(x),cos(x) for each frequency + x
        # (2*F+1)*D
        self.out_dim = (dim_in * ((1 if cat_input else 0) + 2 * self.num_frequencies))

        # Precompute the coefficient multipliers.
        self.register_buffer('coefs', th.as_tensor(np.pi * (2**th.arange(self.num_frequencies)), dtype=th.float))
        self.flatten = flatten

    def forward(self, coords: th.Tensor) -> th.Tensor:
        """
        Args:
            coords: (..., D)
        Returns:
            pos_enc: (..., (2*F+1)*D) if flatten else (..., (2*F+1), D)
        """
        octaves = coords[..., None, :] * self.coefs[:, None]
        s = th.sin(octaves)
        c = th.cos(octaves)
        if self.cat_input:
            out = th.concat([coords[..., None, :], s, c], dim=-2)
        else:
            out = th.concat([s, c], dim=-2)

        # Optionally flatten the output.
        if self.flatten:
            out = out.view(coords.shape[:-1] + (self.out_dim,))
        return out


class PosEncodingSine(nn.Module):
    """
    \\hat{x} = [x;sin(s*Wx)]
    """

    def __init__(self, dim_in: int, dim_out: int, scale: float = 30.0):
        super().__init__()
        self.linear = nn.Sequential(*[
            nn.Linear(dim_in, dim_out),
            # nn.BatchNorm1d(dim_out)
        ])
        self.out_dim = dim_out + dim_in
        self.scale = scale

        with th.no_grad():
            m = self.linear[0]
            num_input = m.weight.size(-1)
            assert (num_input == dim_in)
            m.weight.uniform_(-1 / num_input, 1 / num_input)

    def forward(self, x: th.Tensor):
        s = x.shape
        x_f = x.reshape(-1, x.shape[-1])
        out = th.sin(self.scale * self.linear(x_f))
        out = out.reshape(*s[:-1], out.shape[-1])
        out = th.cat([x, out], dim=-1)
        return out


class PosEncodingLinear(nn.Module):

    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.out_dim = dim_in
        self.linear = nn.Linear(dim_in, dim_out)
        self.out_dim = dim_out + dim_in

    def forward(self, x: th.Tensor) -> th.Tensor:
        y = self.linear(x)
        out = th.cat([x, y], dim=-1)
        return out


class MLP(nn.Module):
    """ Generic multilayer perceptron. """

    def __init__(self,
                 dims: Tuple[int, ...],
                 act_cls: nn.Module = nn.LeakyReLU,
                 activate_output: bool = False,
                 use_bn: bool = True,
                 bias: bool = True,
                 use_ln: bool = False,
                 pre_ln_bias: bool = True):
        super().__init__()
        assert (len(dims) >= 2)

        if isinstance(act_cls, str):
            act_cls = get_activation_function(act_cls)

        layers = []
        for d0, d1 in zip(dims[:-2], dims[1:-1]):
            # FIXME: incorrect `bias` logic
            if not use_ln:
                layer_bias = bias
            else:
                layer_bias = pre_ln_bias
            layers.extend((
                LinearBn(d0, d1, use_bn=use_bn, bias=layer_bias, use_ln=use_ln),
                act_cls(),
            ))
        if activate_output:
            layers.extend((LinearBn(dims[-2], dims[-1], use_bn=use_bn, bias=bias, use_ln=use_ln), act_cls()))
        else:
            # FIXME: not much I can do here except
            # hardcoding... for now
            layers.extend((nn.Linear(dims[-2], dims[-1], bias=bias),))
        self.model = nn.Sequential(*layers)

    def forward(self, x: th.Tensor):
        return self.model(x)


class LinearBn(nn.Module):
    """ Linear layer with optimal batch normalization. """

    def __init__(self, dim_in: int, dim_out: int, use_bn: bool = True, use_ln: bool = False, **kwds):
        super().__init__()

        if use_bn and use_ln:
            raise ValueError('use_bn and use_ln cannot both be true!')

        if use_bn or use_ln:
            if use_bn:
                kwds['bias'] = False
            self.linear = nn.Linear(dim_in, dim_out, **kwds)
            if use_ln:
                self.bn = nn.LayerNorm(dim_out)
            else:
                self.bn = nn.BatchNorm1d(dim_out)
        else:
            self.linear = nn.Linear(dim_in, dim_out, **kwds)
            self.bn = nn.Identity()

    def forward(self, x: th.Tensor) -> th.Tensor:
        x = self.linear(x)
        s = x.shape
        x = x.reshape(-1, s[-1])
        x = self.bn(x)
        x = x.reshape(s)
        return x


class PosEncodingMLP(nn.Module):

    def __init__(self, dim_in: int, dim_out: int, dim_hidden: Tuple[int, ...], act_cls: str = 'gelu'):
        super().__init__()
        self.out_dim = dim_in
        # self.linear = nn.Linear(dim_in, dim_out)
        self.mlp = MLP(merge_shapes(dim_in, dim_hidden, dim_out),
                       act_cls=get_activation_function(act_cls),
                       activate_output=False,
                       use_bn=False,
                       bias=True,
                       use_ln=False)
        self.out_dim = dim_out + dim_in

    def forward(self, x: th.Tensor) -> th.Tensor:
        y = self.mlp(x)
        out = th.cat([x, y], dim=-1)
        return out


class HilbertCode(nn.Module):

    def __init__(self, m: int = 10):
        super().__init__()
        self.m: int = m
        self.register_buffer(
            'PHM',
            th.as_tensor([[0, 1, 3, 2, 7, 6, 4, 5], [4, 5, 7, 6, 3, 2, 0, 1], [6, 7, 5, 4, 1, 0, 2, 3],
                          [2, 3, 1, 0, 5, 4, 6, 7], [0, 1, 7, 6, 3, 2, 4, 5], [4, 5, 3, 2, 7, 6, 0, 1],
                          [2, 3, 5, 4, 1, 0, 6, 7], [6, 7, 1, 0, 5, 4, 2, 3], [0, 7, 3, 4, 1, 6, 2, 5],
                          [2, 5, 1, 6, 3, 4, 0, 7], [4, 3, 5, 2, 7, 0, 6, 1], [4, 3, 7, 0, 5, 2, 6, 1]],
                         dtype=th.long).reshape(-1, 2, 2, 2))
        self.register_buffer(
            'PNM',
            th.as_tensor([[8, 4, 3, 4, 10, 5, 3, 5], [2, 4, 11, 4, 2, 5, 9, 5], [1, 7, 8, 8, 1, 6, 10, 10],
                          [11, 11, 0, 7, 9, 9, 0, 6], [8, 0, 11, 1, 6, 0, 6, 1], [10, 10, 9, 9, 0, 7, 1, 7],
                          [10, 10, 9, 9, 4, 2, 4, 3], [2, 8, 3, 11, 2, 5, 3, 5], [0, 2, 9, 9, 4, 7, 4, 7],
                          [1, 3, 8, 8, 1, 3, 5, 6], [11, 11, 0, 2, 5, 6, 0, 2], [10, 10, 1, 3, 4, 7, 4, 7]],
                         dtype=th.long).reshape(-1, 2, 2, 2))

    def forward(self, p: th.Tensor) -> th.Tensor:
        p = p.to(th.long)
        a: th.Tensor = th.zeros(p.shape[:-1], dtype=th.int32, device=p.device)
        T: th.Tensor = th.zeros(p.shape[:-1], dtype=th.long, device=p.device)
        for q in range(self.m):
            x = p.bitwise_right_shift(self.m - q - 1).bitwise_and_(1)
            i, j, k = th.unbind(x, dim=-1)
            a.bitwise_left_shift_(3).bitwise_or_(self.PHM[T, i, j, k])
            T = self.PNM[T, i, j, k]

        # for i in range(self.m):
        # for i in range(1):
        #    d: int = self.m - i - 1
        #    x = (p >> d) & 1
        #    a = (a << 3) | self.PHM[T,
        #                            x[..., 0],
        #                            x[..., 1],
        #                            x[..., 2]]
        #    T = self.PNM[T,
        #                 x[..., 0],
        #                 x[..., 1],
        #                 x[..., 2]]
        return a


class SpatialSort(nn.Module):

    def __init__(self, code: nn.Module):
        super().__init__()
        self.code = code

    def forward(self, x: th.Tensor, aux: Optional[Dict[str, th.Tensor]] = None) -> th.Tensor:
        with th.no_grad():
            _HMAX: int = (1 << 10) - 1
            # 10-bit x 3 ==> 30-bit < 32 (or 31) bits,
            # so this is correct.
            bmin = th.min(x, dim=-2, keepdim=True).values
            bmax = th.max(x, dim=-2, keepdim=True).values
            # Convert to fixed-point representation
            p = th.floor(_HMAX * (x - bmin) / (bmax - bmin)).to(dtype=th.int32)
            z = self.code(p)
            i = th.argsort(z, dim=-1)
            # i = th.randint(z.shape[-1], size=z.shape,
            #                device=z.device,
            #                dtype=th.long)
        out = th.take_along_dim(x, i[..., None], -2)
        if aux is not None:
            aux['sort_index'] = i
        # out = th.gather(x, -2, i[..., None].expand(x.shape))
        return out


class No_Linear_Proj_FlashMHA(nn.Module):

    def __init__(self,
                 embed_dim,
                 num_heads,
                 bias=True,
                 batch_first=True,
                 attention_dropout=0.0,
                 causal=False,
                 device=None,
                 dtype=None) -> None:
        assert batch_first
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal

        self.num_heads = num_heads
        assert self.embed_dim % num_heads == 0, "self.kdim must be divisible by num_heads"
        self.head_dim = self.embed_dim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"

        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        self.inner_attn = FlashAttention(attention_dropout=attention_dropout)

    def forward(self, x, key_padding_mask=None, need_weights=False):
        """x: (batch, seqlen, hidden_dim) (where hidden_dim = num heads * head dim)
        key_padding_mask: bool tensor of shape (batch, seqlen)
        
        !!!!!!use residual!!!!!
        
        """
        qkv = self.Wqkv(x)
        qkv = rearrange(qkv, 'b s (three h d) -> b s three h d', three=3, h=self.num_heads)
        context, attn_weights = self.inner_attn(qkv,
                                                key_padding_mask=key_padding_mask,
                                                need_weights=need_weights,
                                                causal=self.causal)
        return rearrange(context, 'b s h d -> b s (h d)'), attn_weights


class PointMAESelfAttention(nn.Module):

    @dataclass
    class Config(ConfigBase):
        hidden_size: int = 128
        num_attention_heads: int = 4
        qkv_bias: bool = True
        attention_probs_dropout_prob: float = 0.0
        linear_proj: bool = True  ## attention后过一层mlp

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        if cfg.hidden_size % cfg.num_attention_heads != 0 and not hasattr(cfg, "embedding_size"):
            raise ValueError(f"The hidden size {cfg.hidden_size,} is not a multiple of the number of attention "
                             f"heads {cfg.num_attention_heads}.")

        self.num_attention_heads = cfg.num_attention_heads
        self.attention_head_size = int(cfg.hidden_size / cfg.num_attention_heads)
        if cfg.linear_proj:
            self.attention = FlashMHA(cfg.hidden_size,
                                      cfg.num_attention_heads,
                                      bias=cfg.qkv_bias,
                                      attention_dropout=cfg.attention_probs_dropout_prob)
        else:
            self.attention = No_Linear_Proj_FlashMHA(cfg.hidden_size,
                                                     cfg.num_attention_heads,
                                                     bias=cfg.qkv_bias,
                                                     attention_dropout=cfg.attention_probs_dropout_prob)
        return

    def forward_slow(self,
                     hidden_states,
                     head_mask: Optional[th.Tensor] = None,
                     key_padding_mask: Optional[th.Tensor] = None,
                     output_attentions: bool = False) -> Union[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor]]:
        """
        key_padding_mask:
            0 = keep
            1 = drop
        """
        # == from FlashMHA ==
        # qkv = self.Wqkv(x)
        # qkv = rearrange(qkv, 'b s (three h d) -> b s three h d', three=3, h=self.num_heads)
        # context, attn_weights = self.inner_attn(qkv, key_padding_mask=key_padding_mask,
        #                                         need_weights=need_weights, causal=self.causal)
        # return self.out_proj(rearrange(context, 'b s h d -> b s (h d)')),
        # attn_weights

        # self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        # self.inner_attn = FlashAttention(attention_dropout=attention_dropout)
        # self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)
        qkv = self.attention.Wqkv(hidden_states)
        qkv = einops.rearrange(qkv, '... s (three h d) -> ... three h s d', three=3, h=self.num_attention_heads)
        query_layer, key_layer, value_layer = th.unbind(qkv, dim=-4)

        # Take the dot product between "query" and "key" to get the raw
        # attention scores.
        attention_scores = th.matmul(query_layer, key_layer.transpose(-1, -2))

        # ... h s s // [head, output, input]
        attention_scores = attention_scores / \
            math.sqrt(self.attention_head_size)

        if key_padding_mask is not None:
            # ic(key_padding_mask)
            attention_scores.masked_fill_(key_padding_mask[..., None, :], float('-inf'))

        # Normalize the attention scores to probabilities.
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        # attention_probs = self.dropout(attention_probs)

        # Mask heads if we want to
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = th.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        # new_context_layer_shape = context_layer.size()[
        #     :-2] + (self.all_head_size,)
        context_layer = context_layer.view(*context_layer.shape[:-2], -1)

        context_layer = self.attention.out_proj(context_layer)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        return outputs

    def forward(self,
                hidden_states,
                head_mask: Optional[th.Tensor] = None,
                key_padding_mask: Optional[th.Tensor] = None,
                output_attentions: bool = False) -> Union[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor]]:
        """
        key_padding_mask interface:
            0 = keep
            1 = drop
        """
        assert (head_mask is None)

        if output_attentions:
            # On the other hand, forward_slow implements
            # same logic as common.attention(), which means
            # 0=keep, 1=drop. So we invert again
            # if we use forward_slow().
            x_slow, attn = self.forward_slow(hidden_states,
                                             head_mask,
                                             key_padding_mask=key_padding_mask,
                                             output_attentions=output_attentions)

            # == VALIDATION ==
            if False:
                with th.no_grad():
                    with th.cuda.amp.autocast(True, th.float16):
                        if key_padding_mask is not None:
                            key_padding_mask = ~key_padding_mask
                        x, _ = self.attention(hidden_states, key_padding_mask=key_padding_mask, need_weights=False)
                    ic(hidden_states.shape)  # 1,16,96
                    dx = (x - x_slow)[..., :4, :]
                    ic(dx.min(), dx.max(), dx.std(), dx.mean())
            return (x_slow, attn)

        with th.cuda.amp.autocast(True, th.float16):
            # According to FlashMHA, 1=keep, 0=drop.
            # Thus we invert key_padding_mask
            # to keep ourselves consistent
            # to FlashMHA convention.
            if key_padding_mask is not None:
                key_padding_mask = ~key_padding_mask
            x, attention_probs = self.attention(hidden_states,
                                                key_padding_mask=key_padding_mask,
                                                need_weights=output_attentions)
        x = x.to(dtype=hidden_states.dtype)
        outputs = (x, attention_probs) if output_attentions else (x,)
        return outputs


# Copied from transformers.models.vit.modeling_vit.ViTSelfOutput with
# ViT->ViTMAE
class PointMAESelfOutput(nn.Module):
    """
    The residual connection is defined in PointMAELayer instead of here (as is the case with other models), due to the
    layernorm applied before each block.
    """

    @dataclass
    class Config(ConfigBase):
        hidden_size: int = 128
        hidden_dropout_prob: float = 0.0

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states: th.Tensor, input_tensor: th.Tensor) -> th.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)

        return hidden_states


# Copied from transformers.models.vit.modeling_vit.ViTAttention with
# ViT->ViTMAE
class PointMAEAttention(nn.Module):
    '''Multihead attention
    '''

    @dataclass
    class Config(ConfigBase):
        linear_proj: bool = True  ## attention 后是否使用linear 层
        self_attn: PointMAESelfAttention.Config = field(default_factory=PointMAESelfAttention.Config)
        output: PointMAESelfOutput.Config = field(default_factory=PointMAESelfOutput.Config)

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg

        cfg.self_attn.linear_proj = cfg.linear_proj
        self.attention = PointMAESelfAttention(cfg.self_attn)

        if cfg.linear_proj:
            self.output = PointMAESelfOutput(cfg.output)
        else:
            pass

    def forward(
        self,
        hidden_states: th.Tensor,
        head_mask: Optional[th.Tensor] = None,
        key_padding_mask: Optional[th.Tensor] = None,
        output_attentions: bool = False,
    ) -> Union[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor]]:
        self_outputs = self.attention(hidden_states, head_mask, key_padding_mask, output_attentions)

        if self.cfg.linear_proj:
            attention_output = self.output(self_outputs[0], hidden_states)
        else:
            attention_output = self_outputs[0]

        # add attentions if we output them
        outputs = (attention_output,) + self_outputs[1:]
        return outputs


# Copied from transformers.models.vit.modeling_vit.ViTIntermediate ViT->ViTMAE
class PointMAEIntermediate(nn.Module):
    '''
    feed-forward layer first MLP + activation
    '''

    @dataclass
    class Config(ConfigBase):
        hidden_size: int = 128
        intermediate_size: int = 128
        hidden_act: str = 'gelu'

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        if isinstance(cfg.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[cfg.hidden_act]
        else:
            self.intermediate_act_fn = cfg.hidden_act

    def forward(self, hidden_states: th.Tensor) -> th.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)

        return hidden_states


# Copied from transformers.models.vit.modeling_vit.ViTOutput ViT->ViTMAE
class PointMAEOutput(nn.Module):
    '''
    feed-forward layer second MLP + residual link
    '''

    @dataclass
    class Config(ConfigBase):
        intermediate_size: int = 128
        hidden_size: int = 128
        hidden_dropout_prob: float = 0.0

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.hidden_dropout_prob)

    def forward(self, hidden_states: th.Tensor, input_tensor: th.Tensor) -> th.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)

        hidden_states = hidden_states + input_tensor

        return hidden_states


# Copied from transformers.models.vit.modeling_vit.ViTLayer with ViT->ViTMAE
class PointMAELayer(nn.Module):
    """This corresponds to the Block class in the timm implementation."""

    @dataclass
    class Config(ConfigBase):
        attention: PointMAEAttention.Config = field(default_factory=PointMAEAttention.Config)
        intermediate: PointMAEIntermediate.Config = field(default_factory=PointMAEIntermediate.Config)
        output: PointMAEOutput.Config = field(default_factory=PointMAEOutput.Config)
        hidden_size: int = 128
        layer_norm_eps: float = 1e-6
        use_adapter: bool = False
        adapter_dim: int = 64

        def __post_init__(self):
            self.attention = recursive_replace_map(self.attention, {
                'self_attn.hidden_size': self.hidden_size,
                'output.hidden_size': self.hidden_size,
            })
            self.intermediate = recursive_replace_map(self.intermediate, {'hidden_size': self.hidden_size})
            self.output = recursive_replace_map(self.output, {'hidden_size': self.hidden_size})

    def __init__(self, cfg: Config, use_adapter: bool) -> None:
        super().__init__()
        self.seq_len_dim = 1
        self.attention = PointMAEAttention(cfg.attention)
        self.intermediate = PointMAEIntermediate(cfg.intermediate)
        self.output = PointMAEOutput(cfg.output)
        self.layernorm_before = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.layernorm_after = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.use_adapter = use_adapter
        if use_adapter:
            self.use_adapter = True
            self.adapter = nn.Sequential(nn.Linear(cfg.hidden_size, cfg.adapter_dim), nn.ELU(),
                                         nn.Linear(cfg.adapter_dim, cfg.hidden_size))
            # FIXME: HARDCORDED std
            for k, v in self.adapter.named_parameters():
                nn.init.normal_(v, std=1e-3)

    def forward(
        self,
        hidden_states: th.Tensor,
        head_mask: Optional[th.Tensor] = None,
        key_padding_mask: Optional[th.Tensor] = None,
        output_attentions: bool = False,
    ) -> Union[Tuple[th.Tensor, th.Tensor], Tuple[th.Tensor]]:
        self_attention_outputs = self.attention(
            # in ViTMAE, layernorm is applied before self-attention
            self.layernorm_before(hidden_states),
            head_mask,
            key_padding_mask,
            output_attentions=output_attentions,
        )
        attention_output = self_attention_outputs[0]
        # add self attentions if we output attention weights
        outputs = self_attention_outputs[1:]

        # first residual connection
        hidden_states = attention_output + hidden_states

        # in ViTMAE, layernorm is also applied after self-attention
        layer_output = self.layernorm_after(hidden_states)
        layer_output = self.intermediate(layer_output)

        # second residual connection is done here
        layer_output = self.output(layer_output, hidden_states)

        # adapter
        if self.use_adapter:
            adapter_feature = self.adapter(layer_output)
            layer_output = layer_output + adapter_feature

        outputs = (layer_output,) + outputs
        return outputs


class PointMAEEncoder(nn.Module):

    @dataclass
    class Config(ConfigBase):
        layer: PointMAELayer.Config = field(default_factory=PointMAELayer.Config)
        num_hidden_layers: int = 4
        use_adapter: bool = False

    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.config = cfg
        # FIXME: HARDCORDED selection of adapter
        self.layer = nn.ModuleList([
            PointMAELayer(cfg.layer, (l < cfg.num_hidden_layers - 1) & cfg.use_adapter)
            for l in range(cfg.num_hidden_layers)
        ])

    def forward(self,
                hidden_states: th.Tensor,
                head_mask: Optional[th.Tensor] = None,
                key_padding_mask: Optional[th.Tensor] = None,
                output_attentions: bool = False,
                output_hidden_states: bool = False) -> Tuple[th.Tensor, ...]:
        """
        key_padding_mask:
            0 = keep
            1 = drop
        """

        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_head_mask = head_mask[i] if head_mask is not None else None
            layer_outputs = layer_module(hidden_states, layer_head_mask, key_padding_mask, output_attentions)

            hidden_states = layer_outputs[0]

            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        return (hidden_states, all_hidden_states, all_self_attentions)


class KNNPatchEncoder(nn.Module):
    """
    DGCNN-style patch encoder that builds
    neighborhood graph (once) and applies
    edge convolution
    """

    def __init__(self, patch_size: int, encoder_channel: int, d: int = 3, k: int = 8, f: int = 128):
        super().__init__()
        self.d = d
        self.k = k
        self.ec1 = MLP((d * 2, f // 2), act_cls='elu', use_bn=False, use_ln=True)
        self.ec2 = MLP((f // 2 * 2, f), act_cls='elu', use_bn=False, use_ln=True)
        self.out_project = nn.Linear(f, encoder_channel)

    def extra_repr(self):
        return F'd={self.d}, k={self.k},'

    def _edge_conv(self, x: th.Tensor, i: th.Tensor, L: th.Tensor, m: nn.Module):
        # "source" nodes
        src = einops.repeat(x, '... n d -> ... n k d', k=self.k)
        # "target" nodes (neighbors)
        dst = _knn_gather(x, i)  # , L)
        edge = th.cat([src, dst], dim=-1)  # d -> d*2
        feat = m(edge).max(dim=-2).values
        return feat

    def forward(self, x: th.Tensor):
        s = x.shape
        # n = patch size
        # k = num neighbor
        # f = feature dim

        # Move num patch to batch dimension
        x = einops.rearrange(x, '... g n d -> (... g) n d')

        # THIS IS ONLY POSSIBLE
        # BECAUSE I KNOW I"M ONLY
        # GOING TO USE THIS KNN OP
        # ON X without the gradients I think?
        L = th.full((x.shape[0],), x.shape[1], dtype=th.int64, device=x.device)
        with th.no_grad():
            _, nn_idx, _ = knn_points(x, x, L, L, K=self.k, return_nn=False, return_sorted=False)

        # Apply two edge covolution iterations
        f = self._edge_conv(x, nn_idx, L, self.ec1)
        f = self._edge_conv(f, nn_idx, L, self.ec2)
        f = f.mean(dim=-2)  # aggregate across points
        f = self.out_project(f)  # project to output dimension
        f = f.reshape(*s[:-2], -1)
        return f


class MiniPNPatchEncoder(nn.Module):

    def __init__(self, out_dim: int):
        super().__init__()
        # patch size = (32, 3) = 96
        # it would be stupid to exceed 96 by a large margin
        self.mlp1 = MLP((3, 16), use_bn=False, use_ln=True, activate_output=True)
        self.mlp2 = MLP((32, out_dim), use_bn=False, use_ln=True, activate_output=True)

    def forward(self, x: th.Tensor):
        x = self.mlp1(x)
        x_l = x
        x_g = th.max(x, dim=-2, keepdim=True).values.expand_as(x_l)
        x = th.cat([x_l, x_g], dim=-1)
        x = self.mlp2(x).max(dim=-2).values
        return x


class MLPPatchEncoder(nn.Module):

    @dataclass
    class Config(ConfigBase):
        hidden: Tuple[int, ...] = (256, 256)
        sort: bool = False
        pre_ln_bias: bool = False

    def __init__(self, cfg: Config, patch_size: int, encoder_channel: int):
        super().__init__()
        self.cfg = cfg
        dims = merge_shapes(patch_size * 3, cfg.hidden, encoder_channel)
        self.mlp = MLP(dims,
                       get_activation_function('gelu'),
                       activate_output=False,
                       use_bn=False,
                       bias=True,
                       use_ln=True,
                       pre_ln_bias=cfg.pre_ln_bias)
        if cfg.sort:
            self.sort = SpatialSort(th.jit.script(HilbertCode()))

    def forward(self, x: th.Tensor, target_pc=False):
        with th.no_grad():
            if self.cfg.sort:
                x = self.sort(x)
        x = einops.rearrange(x, '... g n three -> ... g (n three)', three=3)
        out = self.mlp(x)
        return out


class ConvPatchEncoder(nn.Module):  # Embedding module

    def __init__(self, encoder_channel: int, latent_channel: int = 64, in_channel: int = 3, norm='bn'):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.in_channel = in_channel
        self.norm = norm

        norm_type = None
        if norm == 'bn':
            norm_type = nn.BatchNorm1d
        elif norm == 'ln':
            norm_type = nn.LayerNorm
        else:
            raise NotImplementedError

        self.first_conv = nn.Sequential(
            nn.Conv1d(in_channel, latent_channel // 2, 1),  # 3, 32
            norm_type(latent_channel // 2),
            nn.ReLU(inplace=True),
            nn.Conv1d(latent_channel // 2, latent_channel, 1)  # (32, 64)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(latent_channel * 2, self.encoder_channel, 1),  # (64, 128)
            norm_type(self.encoder_channel),
            nn.ReLU(inplace=True),
            nn.Conv1d(self.encoder_channel, self.encoder_channel, 1)  # (128, 128)
        )

    def forward(self, point_groups, target_pc=False):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n, _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, self.in_channel)

        # encoder
        # feature = self.first_conv(point_groups.transpose(2, 1))  # BG 256 n
        x = point_groups.transpose(2, 1)
        x = self.first_conv[0](x)
        if self.norm == 'bn':
            x = self.first_conv[1](x)
        else:
            x = self.first_conv[1](x.transpose(2, 1)).transpose(2, 1)
        x = self.first_conv[2:](x)

        feature_global = th.max(x, dim=2, keepdim=True)[0]  # BG 256 1
        feature = th.cat([feature_global.expand(-1, -1, n), x], dim=1)  # BG 512 n

        ###global conv
        # feature = self.second_conv(feature)  # BG 1024 n
        glob_x = self.second_conv[0](feature)
        if self.norm == 'bn':
            glob_x = self.second_conv[1](glob_x)
        else:
            glob_x = self.second_conv[1](glob_x.transpose(2, 1)).transpose(2, 1)
        glob_x = self.second_conv[2:](glob_x)

        feature_global = th.max(glob_x, dim=2, keepdim=False)[0]  # BG 1024

        return feature_global.reshape(bs, g, self.encoder_channel)


class GroupHilbert(nn.Module):

    def __init__(self, patch_size: int, patch_overlap: float = 1.0, true_patch_size: Optional[int] = None):
        super().__init__()
        self.patch_size = patch_size
        self.patch_overlap = patch_overlap
        if true_patch_size is None:
            assert (patch_overlap == 1.0)
            true_patch_size = patch_size
        self.true_patch_size = true_patch_size

    def _group(self, x: th.Tensor, sub: bool = True) -> th.Tensor:
        """
        Args:
            x: (..., N, D) point cloud (sorted)
        Returns:
            p: (..., S, P, D) patches
            c: (..., S, D) patch centers
        """
        s = x.shape  # ..., N D
        if self.patch_overlap == 1.0:
            x = x.reshape(*x.shape[:-2], -1, self.patch_size, 3)
            c = x.mean(dim=-2, keepdim=True)
            p = x
            if sub:
                p = p - c
            p = p.reshape(*s[:-2], -1, *p.shape[-2:])
            c = c.reshape(*s[:-2], -1, p.shape[-1])
        else:
            xx = x.reshape(*x.shape[:-2], -1, self.patch_size, 3)
            num_patch: int = x.shape[-2] // self.patch_size
            s1 = (*s[:-2], num_patch, self.true_patch_size, 3)
            s2 = (*s[1:-2], num_patch, self.patch_stride, 3, 1)
            strides = np.cumprod(s2[::-1])[::-1]
            strides = list([int(x) for x in strides])
            strides[:-3] = xx.stride()[:-3]
            strides = tuple(strides)
            x = x.as_strided(s1, strides)
            c = x.mean(dim=-2, keepdim=True)
            p = x
            if sub:
                p = p - c
            c = c.reshape(*s[:-2], -1, x.shape[-1])
        return p, c

    def forward(self,
                x: th.Tensor,
                center: Optional[th.Tensor] = None,
                sub: bool = True,
                aux: Optional[Dict[str, th.Tensor]] = None) -> Tuple[th.Tensor, th.Tensor]:
        # x = self.sort(x)
        p, c = self._group(x, sub=sub)
        return (p, c)


class GroupFPS(nn.Module):

    def __init__(self,
                 patch_size: int,
                 true_patch_size: Optional[int] = None,
                 random_start_point: Optional[bool] = False):
        super().__init__()
        self.patch_size = patch_size
        if true_patch_size is None:
            true_patch_size = patch_size
        self.true_patch_size = true_patch_size
        self.random_start_point = random_start_point

    def forward(self,
                x: th.Tensor,
                center: Optional[th.Tensor] = None,
                sub: bool = True,
                sort: bool = True,
                aux: Optional[Dict[str, th.Tensor]] = None) -> Tuple[th.Tensor, th.Tensor]:

        s = x.shape
        x = x.reshape(-1, *x.shape[-2:])

        if center is None:
            c, _ = sample_farthest_points(x,
                                          K=x.shape[-2] // self.patch_size,
                                          random_start_point=self.random_start_point)
        else:
            c = center

        _, nn_idx, p = knn_points(c, x, K=self.true_patch_size, return_nn=True, return_sorted=sort)

        c = c.reshape(*s[:-2], *c.shape[1:])
        p = p.reshape(*s[:-2], *p.shape[1:])
        if aux is not None:
            # nn_idx = nn_idx.reshape(*s[:-2], nn_idx.shape[1:])
            aux['fps_nn_idx'] = nn_idx
        if sub:
            p -= c[..., None, :]
        return (p, c)


class GroupHilbertV2(nn.Module):

    def __init__(self, patch_size: int, recenter: bool = False):
        super().__init__()
        self.recenter = recenter
        out = get_group_module('hilbert', patch_size, 1.0)
        (self.sort, self.group, self.true_patch_size, self.patch_stride) = out

    def forward(self, x: th.Tensor, sort: bool = True, aux: Optional[Dict[str, th.Tensor]] = None):
        assert (sort)
        _aux = {}
        x = self.sort(x, aux=_aux)
        if aux is not None:
            aux['patch_index'] = _aux.pop('sort_index').reshape(*x.shape[:-2], -1, self.true_patch_size)
        p, c = self.group(x, aux=aux, sub=False)
        if self.recenter:
            c = p.mean(dim=-2)
        return (p, c)


class GroupFPSV2(nn.Module):

    def __init__(self, patch_size: int, recenter: bool = False, random_start_point: bool = False):
        super().__init__()
        self.recenter = recenter
        out = get_group_module('fps', patch_size, 1.0, FPS_random_start_point=random_start_point)
        (_, self.group, self.true_patch_size, self.patch_stride) = out

    def forward(self, x: th.Tensor, sort: bool = True, aux: Optional[Dict[str, th.Tensor]] = None):
        _aux = {}
        p, c = self.group(x, aux=_aux, sort=sort, sub=False)
        if aux is not None:
            aux['patch_index'] = _aux.pop('fps_nn_idx').reshape(*x.shape[:-2], -1, self.true_patch_size)
        if self.recenter:
            c = p.mean(dim=-2)
        return (p, c)
