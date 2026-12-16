"""Parallel fixed-address byte routes. No loop over sequence positions."""

import torch
from torch.nn import functional as F


def addresses(ids, bank, *, persistent=False):
    """Return source indices, with -1 for empty slots."""
    length = ids.shape[1]
    slots = 9 if bank else 5
    t = torch.arange(length, device=ids.device).view(1, length, 1)
    index = torch.arange(slots, device=ids.device)
    if persistent and bank == 0:
        # Write once, in arrival order. A future anchor is still empty.
        sources = torch.where(t >= index, index, -1).expand(ids.shape[0], -1, -1)
    else:
        key = (ids ^ (ids >> 4) if bank else ids) % slots
        write = key.unsqueeze(-1) == index
        sources = torch.where(write, t, -1).cummax(dim=1).values
    recent = t - torch.arange(7, device=ids.device)
    # A clamp here becomes a symbolic Max over the slot index when Inductor
    # fuses the cat. Select the empty sentinel before broadcasting over the batch.
    recent = torch.where(recent < 0, -1, recent)
    return torch.cat((recent.expand(ids.shape[0], -1, -1), sources), dim=-1)


def _table(e, gates, bank, byte):
    """One row per slot and byte, with an all-zero row for the empty sentinel."""
    wire = torch.where((byte & 32) != 0, (byte >> (2 - bank)) % 5, 5)
    rows = gates.index_select(1, wire) * e
    return F.pad(rows, (0, 0, 0, 1))


def mix(ids, e, gate, *, persistent=False):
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
        source = addresses(ids, bank, persistent=persistent)
        values = tokens.gather(1, (source + 1).flatten(1)).view_as(source)
        if persistent and bank == 1:
            # A translation on Z/256 replaces the duplicated seventh lag.
            total = ids.cumsum(1).unsqueeze(-1) & 255
            values = torch.cat((values[..., :6], total, values[..., 7:]), dim=-1)
        offsets = 257 * torch.arange(len(gates), device=ids.device)
        sums.append(
            F.embedding_bag((values + offsets).flatten(0, 1), table, mode="sum").view(
                *ids.shape, -1
            )
        )
    return sums


def advance(ids, state):
    """Append a nonempty chunk of validated int64 IDs to a packed HX04 state.

    Return the 28 logical reads for its last byte and the next 24 carried bytes.
    The seven recent occupancy bits also tell us how many anchors have filled.
    """
    old = state.long()
    bits = torch.arange(16, device=ids.device)
    mask = old[:, 21:22] + (old[:, 22:23] << 8)
    filled = ((mask >> bits) & 1).bool()
    recent = torch.cat((ids.flip(1), old[:, :7]), dim=1)[:, :7]
    # Shift the old occupancy by the size of this chunk, saturating at seven.
    occupied = filled[:, :7].sum(1, keepdim=True)
    active = bits[:7] < occupied + ids.shape[1]
    offset = bits[:5] - occupied
    first = torch.where(
        (offset >= 0) & (offset < ids.shape[1]),
        ids.gather(1, offset.clamp(0, ids.shape[1] - 1)),
        old[:, 16:21],
    )
    latest = old[:, 7:16]
    valid = filled[:, 7:]
    if ids.shape[1] == 1:
        key = (ids ^ (ids >> 4)) % 9
        latest = latest.scatter(1, key, ids)
        valid = valid.scatter(1, key, True)
    else:
        index = addresses(ids, 1)[:, -1, 7:]
        latest = torch.where(index < 0, latest, ids.gather(1, index.clamp_min(0)))
        valid = valid | (index >= 0)

    total = (old[:, 23:] + ids.sum(1, keepdim=True)) & 255
    live = torch.cat((active, valid), dim=1)
    mask = (live.long() << bits).sum(1, keepdim=True)
    packed = torch.cat((recent, latest, first, mask & 255, mask >> 8, total), dim=1)
    recent = torch.where(active, recent, 256)
    first = torch.where(active[:, :5], first, 256)
    latest = torch.where(valid, latest, 256)
    slots = torch.cat((recent, first, recent[:, :6], total, latest), dim=1)
    return slots, packed.to(torch.uint8)
