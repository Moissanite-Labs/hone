"""Hone-X v3. Fixed byte routes and integer-forward training."""

import math

import torch
from torch import nn
from torch.nn import functional as F


# Keep both STE forwards out of place. Under torch.compile in PyTorch 2.11,
# returning a mutated temporary can silently zero the straight-through gradient.
class _Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, limit):
        ctx.save_for_backward(x)
        ctx.limit = limit
        return (x + 0.5).floor().clamp(-limit, limit)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return grad * (x.abs() <= ctx.limit), None


def integer(x, limit=127):
    return _Round.apply(x, limit)


class _FourLevels(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain):
        # Direct projection from the master onto gain * {-3, -1, 1, 3}.
        return (x * (64 / gain)).floor().clamp(-2, 1).mul(2).add(1).mul(gain)

    @staticmethod
    def backward(ctx, grad):
        return grad * 128, None


def gains(d, width, depth):
    return (
        max(1, round(4 * math.sqrt(120 / d))),
        max(1, round(3 * math.sqrt(920 / (width * depth)))),
    )


class Stage(nn.Module):
    def __init__(self, d, width, depth):
        super().__init__()
        self.up = nn.Linear(d, width, bias=False)
        self.down = nn.Linear(width, d, bias=False)
        self.r = nn.Parameter(torch.randn(3, d // 3, d // 3) * 0.095)
        self.br = nn.Parameter(torch.zeros(d))
        self.up_gain, self.down_gain = gains(d, width, depth)

    def forward(self, z):
        u = _FourLevels.apply(self.up.weight, self.up_gain)
        v = _FourLevels.apply(self.down.weight, self.down_gain)
        return _stage(z, u, v, integer(self.r * 8, 1), integer(self.br * 32))


def _stage(z, u, v, r, bias):
    """Apply a stage on the integer grid, shared by training and incremental decoding."""
    h = F.relu(integer(F.linear(z, u).float() / 128))
    z = integer(z + F.linear(h, v).float() / 128)
    a, b, c = r.unbind()
    first, second, third = (z + bias).chunk(3, dim=-1)
    first = integer(first)
    second = integer(second + F.linear(first, a).float() / 64)
    third = integer(
        third + (F.linear(first, b).float() + F.linear(second, c).float()) / 64
    )
    return torch.cat((first, second, third), dim=-1)


class HoneX(nn.Module):
    def __init__(self, d=120, width=460, depth=2, *, persistent=False):
        super().__init__()
        if d <= 0 or d % 24 or width <= 0 or width % 4 or depth < 2:
            raise ValueError(
                "expected d a multiple of 24, width a multiple of 4 and depth >= 2"
            )
        self.d, self.width, self.depth = d, width, depth
        self.persistent = persistent
        self.e = nn.Parameter(torch.randn(256, d) * 0.65)
        init = torch.tensor(
            [0.8, 0.5, 0.4, 0.32, 0.25, 0.2, 0.15]
            + [0.09] * 5
            + [0.3, 0.22, 0.18, 0.14, 0.12, 0.1, 0.08]
            + [0.08] * 9
        )
        self.gate = nn.Parameter(
            (torch.randn(28, 1, d).sign() * init[:, None, None])
            .expand(-1, 6, -1)
            .clone()
        )
        self.layers = nn.ModuleList([Stage(d, width, depth) for _ in range(depth)])
        self.out = nn.Linear(d, 256, bias=False)

    def mix(self, ids, e, gate):
        from .routing import mix

        return mix(ids, e, gate, persistent=self.persistent)

    def forward(self, ids):
        banks = self.mix(ids, integer(self.e * 32), integer(self.gate * 128))
        z = 0
        for i, layer in enumerate(self.layers):
            if i < 2:
                z = integer(z + banks[i] / 128)
            z = layer(z)
        return F.linear(z, integer(self.out.weight * 128)).float() / 4096
