"""Byte-level pre-norm Transformer control with causal SDPA."""

import torch
from torch import nn
from torch.nn import functional as F


class RMS(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        x = x.float()
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-5) * self.weight


def rotate(x, cos, sin):
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d: int, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1 = RMS(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMS(d)
        self.up = nn.Linear(d, width, bias=False)
        self.down = nn.Linear(width, d, bias=False)

    def forward(self, x, cos, sin):
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        # Keep Q, K and V in the same dtype for fused SDPA under autocast.
        cos, sin = cos.to(q.dtype), sin.to(q.dtype)
        a = F.scaled_dot_product_attention(
            rotate(q, cos, sin), rotate(k, cos, sin), v, is_causal=True
        )
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Rope(nn.Module):
    def __init__(self, d: int, width: int, depth: int = 2, heads: int = 4):
        super().__init__()
        if min(d, width, depth, heads) <= 0 or d % (2 * heads):
            raise ValueError("positive dimensions and even head size required")
        self.emb = nn.Embedding(256, d)
        self.blocks = nn.ModuleList(Block(d, width, heads) for _ in range(depth))
        self.norm = RMS(d)
        self.out = nn.Linear(d, 256, bias=False)
        h = d // heads
        freqs = 1.0 / (10000.0 ** (torch.arange(0, h, 2) / h))
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device, dtype=torch.float32)
        phase = torch.outer(positions, self.freqs)
        cos, sin = phase.cos(), phase.sin()
        x = self.emb(ids)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.out(self.norm(x))
