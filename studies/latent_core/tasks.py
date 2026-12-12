"""Streaming tasks with two-bit answers and separate supervision traces."""

from itertools import permutations, product
from typing import NamedTuple

import torch
from torch import Tensor

SLOTS = 8
CLASSES = 4
TRAIN_DEPTHS = (2, 4, 6, 8)
OOD_DEPTHS = (16, 32, 64)
TASKS = ("A", "B", "C")


class Batch(NamedTuple):
    """A prefix of key/value records, an initial word and an instruction stream."""

    keys: Tensor
    values: Tensor
    start: Tensor
    ops: Tensor


# Each row encodes two directed edge colours. Exclude commuting pairs so
# swapping the order of the two instructions can change the destination.
_GRAPHS = torch.tensor([
    left + right
    for left, right in product(permutations(range(CLASSES)), repeat=2)
    if any(left[right[i]] != right[left[i]] for i in range(CLASSES))
])


def _xor_trace(start: Tensor, words: Tensor) -> Tensor:
    """Parallel prefix XOR via independent bit parities."""
    low = words.cumsum(dim=1) & 1
    high = (words & 2).cumsum(dim=1) & 2
    return start[:, None] ^ low ^ high


def sample(
    task: str, depth: int, n: int, rng: torch.Generator, burst: int = 0
) -> tuple[Batch, Tensor]:
    """Draw n examples and return each post-instruction state as a target.

    The independent, uniform start and bijective steps give a uniform marginal
    answer on all three tasks. A burst consumes no randomness, so restoring
    the generator state pairs each attacked example with its clean counterpart.
    """
    if task not in TASKS or depth < 1 or n < 1:
        raise ValueError("Expected task A, B or C and positive depth and batch size")
    if burst < 0 or (burst and task == "B"):
        raise ValueError("Only A and C support nonnegative collision bursts")

    start = torch.randint(CLASSES, (n,), generator=rng)
    if task == "C":
        # Push in order. Each subsequent mask gates one pop in LIFO order.
        keys = torch.arange(depth).expand(n, -1)
        values = torch.randint(CLASSES, (n, depth), generator=rng)
        ops = torch.randint(2, (n, depth), generator=rng)
        trace = _xor_trace(start, values.flip(1) * ops)
        if burst:
            # Revisit both tiers. A fixed XOR on every key can cancel in
            # pairs, so vary the nonzero difference across frame addresses.
            repeat = (torch.arange(burst) % depth).expand(n, -1)
            wrong = values.gather(1, repeat) ^ (1 + repeat % (CLASSES - 1))
            keys = torch.cat((keys, repeat), dim=1)
            values = torch.cat((values, wrong), dim=1)
        return Batch(keys, values, start, ops), trace

    keys = torch.rand((n, SLOTS), generator=rng, dtype=torch.float64).argsort(dim=1)
    if task == "A":
        # Query the first record exactly once so its contribution cannot cancel.
        values = torch.randint(CLASSES, (n, SLOTS), generator=rng)
        rest = torch.randint(1, SLOTS, (n, depth - 1), generator=rng)
        indices = torch.cat((torch.zeros_like(keys[:, :1]), rest), dim=1)
        ops = keys.gather(1, indices)
        trace = _xor_trace(start, values.gather(1, indices))
        if burst:
            keys = torch.cat((keys, keys[:, :1].expand(-1, burst)), dim=1)
            wrong = values[:, :1] ^ (CLASSES - 1)
            values = torch.cat((values, wrong.expand(-1, burst)), dim=1)
    else:
        graph = _GRAPHS[torch.randint(len(_GRAPHS), (n,), generator=rng)]
        values = graph.gather(1, keys)
        ops = torch.randint(2, (n, depth), generator=rng)
        node = start[:, None]
        path = []
        for offset in (CLASSES * ops).split(1, dim=1):
            node = graph.gather(1, offset + node)
            path.append(node)
        trace = torch.cat(path, dim=1)
    return Batch(keys, values, start, ops), trace
