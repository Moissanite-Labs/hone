"""Parallel fixed-address byte routes. No loop over sequence positions."""

import torch
from torch.nn import functional as F


def addresses(ids, bank):
    """Return source indices, with -1 for empty slots."""
    length = ids.shape[1]
    slots = 9 if bank else 5
    key = (ids ^ (ids >> 4) if bank else ids) % slots
    t = torch.arange(length, device=ids.device).view(1, length, 1)
    write = key.unsqueeze(-1) == torch.arange(slots, device=ids.device)
    latest = torch.where(write, t, -1).cummax(dim=1).values
    recent = t - torch.arange(7, device=ids.device)
    # A clamp here becomes a symbolic Max over the slot index when Inductor
    # fuses the cat. Select the empty sentinel before broadcasting over the batch.
    recent = torch.where(recent < 0, -1, recent)
    return torch.cat((recent.expand(ids.shape[0], -1, -1), latest), dim=-1)


def _table(e, gates, bank, byte):
    """One row per slot and byte, with an all-zero row for the empty sentinel."""
    wire = torch.where((byte & 32) != 0, (byte >> (2 - bank)) % 5, 5)
    rows = gates.index_select(1, wire) * e
    return F.pad(rows, (0, 0, 0, 1))


def mix(ids, e, gate):
    # Stationary wires let us form a differentiable table *once* per batch.
    # An embedding bag reads all live slots without saving B*T*28*d products.
    if ids.ndim != 2 or ids.dtype not in (torch.long, torch.int32, torch.uint8):
        raise ValueError("expected a batch of byte ID sequences")
    ids = ids.long()
    byte = torch.arange(256, device=ids.device)
    # This lookup also rejects invalid byte IDs before applying slot offsets.
    tokens = F.pad(byte.index_select(0, ids.flatten()).view_as(ids), (1, 0), value=256)
    sums = []
    for bank, gates in enumerate(gate.split((12, 16))):
        table = _table(e, gates, bank, byte).flatten(0, 1)
        source = addresses(ids, bank)
        values = tokens.gather(1, (source + 1).flatten(1)).view_as(source)
        offsets = 257 * torch.arange(len(gates), device=ids.device)
        sums.append(
            F.embedding_bag((values + offsets).flatten(0, 1), table, mode="sum").view(
                *ids.shape, -1
            )
        )
    return sums
