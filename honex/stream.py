"""Frozen PyTorch byte decoder with explicit, independent state for each stream."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import HoneX, _FourLevels, _stage, integer
from .routing import _table, advance


class _FrozenStage(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.register_buffer("up", _FourLevels.apply(layer.up.weight, layer.up_gain))
        self.register_buffer(
            "down", _FourLevels.apply(layer.down.weight, layer.down_gain)
        )
        self.register_buffer("r", integer(layer.r * 8, 1))
        self.register_buffer("bias", integer(layer.br * 32))

    def forward(self, z):
        return _stage(z, self.up, self.down, self.r, self.bias)


class Stream(nn.Module):
    """Take a snapshot of a HoneX. All weights live in buffers on the source device."""

    @torch.no_grad()
    def __init__(self, model: HoneX):
        super().__init__()
        if not isinstance(model, HoneX) or model.e.dtype != torch.float32:
            raise TypeError("expected a HoneX with FP32 master weights")
        self.persistent = model.persistent
        self.register_buffer("vocab", torch.arange(256, device=model.e.device))
        e = integer(model.e * 32)
        gate = integer(model.gate * 128)
        tables = [
            _table(e, g, i, self.vocab) for i, g in enumerate(gate.split((12, 16)))
        ]
        self.register_buffer("table", torch.cat(tables))
        self.layers = nn.ModuleList(_FrozenStage(layer) for layer in model.layers)
        self.register_buffer("out", integer(model.out.weight * 128))
        self.eval()

    def initial_state(self, batch: int):
        """Start HX04 with empty masks or HX03 with its original empty sentinel."""
        if batch <= 0:
            raise ValueError("expected a positive batch size")
        if self.persistent:
            return torch.zeros((batch, 24), dtype=torch.uint8, device=self.table.device)
        return torch.full((batch, 28), 256, dtype=torch.int16, device=self.table.device)

    def forward(self, token, state):
        """Read [batch] bytes and return [batch, 256] next-byte logits and a new state."""
        if token.ndim != 1 or token.dtype not in (torch.uint8, torch.int32, torch.long):
            raise ValueError("expected a vector of byte IDs")
        t = self.vocab.index_select(0, token.long()).unsqueeze(1)
        if self.persistent:
            if state.shape != (token.shape[0], 24) or state.dtype != torch.uint8:
                raise ValueError("expected [batch, 24] uint8 state")
            slots, updated = advance(t, state)
        else:
            if state.shape != (token.shape[0], 28) or state.dtype != torch.int16:
                raise ValueError("expected [batch, 28] int16 state")
            old = state.long()
            first = old[:, 7:12].scatter(1, t % 5, t)
            second = old[:, 19:].scatter(1, (t ^ (t >> 4)) % 9, t)
            slots = torch.cat((t, old[:, :6], first, t, old[:, 12:18], second), dim=1)
            updated = slots.to(torch.int16)

        # Gather along the byte axis so a malformed slot cannot alias another table.
        index = slots.T.unsqueeze(-1).expand(-1, -1, self.table.shape[-1])
        rows = self.table.gather(1, index)
        z = 0
        for i, layer in enumerate(self.layers):
            if i < 2:
                bank = rows[:12] if i == 0 else rows[12:]
                z = integer(z + bank.sum(0) / 128)
            z = layer(z)
        return F.linear(z, self.out).float() / 4096, updated
