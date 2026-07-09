import math

import torch
import torch.nn as nn


class FlashAttention(nn.Module):
    """Small PyTorch fallback matching the subset of flash-attn used by GOMP."""

    def __init__(self, attention_dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, qkv, key_padding_mask=None, need_weights=False, causal=False):
        # qkv: [batch, seq, 3, heads, head_dim]
        q, k, v = qkv.unbind(dim=2)
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(q.shape[-1])

        if causal:
            seq_q, seq_k = scores.shape[-2], scores.shape[-1]
            causal_mask = torch.ones(seq_q, seq_k, dtype=torch.bool, device=scores.device).triu(1)
            scores = scores.masked_fill(causal_mask, float("-inf"))

        if key_padding_mask is not None:
            keep = key_padding_mask.bool()
            scores = scores.masked_fill(~keep[:, None, None, :], float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        context = torch.einsum("bhqk,bkhd->bqhd", attn, v)
        return context, attn if need_weights else None


class FlashMHA(nn.Module):
    """Drop-in fallback for flash_attn.flash_attention.FlashMHA."""

    def __init__(
        self,
        embed_dim,
        num_heads,
        bias=True,
        batch_first=True,
        attention_dropout=0.0,
        causal=False,
        device=None,
        dtype=None,
        **kwargs,
    ):
        super().__init__()
        if not batch_first:
            raise ValueError("This fallback only supports batch_first=True")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        factory_kwargs = {"device": device, "dtype": dtype}
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.causal = causal
        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        self.inner_attn = FlashAttention(attention_dropout=attention_dropout)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)

    def forward(self, x, key_padding_mask=None, need_weights=False):
        qkv = self.Wqkv(x)
        qkv = qkv.reshape(x.shape[0], x.shape[1], 3, self.num_heads, self.head_dim)
        context, attn = self.inner_attn(
            qkv,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            causal=self.causal,
        )
        context = context.reshape(x.shape[0], x.shape[1], self.embed_dim)
        return self.out_proj(context), attn
