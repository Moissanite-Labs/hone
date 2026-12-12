"""Causal Transformer with a parallel teacher-forced path and cached decoding."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .latent import OP_OFFSET
from .tasks import CLASSES, SLOTS, Batch

WIDTH = 40
HEADS = 2
FF = 96
LAYERS = 2
Cache = tuple[Tensor, Tensor]


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, FF),
                                 nn.ReLU(), nn.Linear(FF, WIDTH))

    def forward(self, x: Tensor, bias: Tensor, cache: Cache | None):
        n, length, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).view(
            n, length, 3, HEADS, WIDTH // HEADS
        ).permute(2, 0, 3, 1, 4).unbind()
        if cache is not None:
            k = torch.cat((cache[0], k), dim=2)
            v = torch.cat((cache[1], v), dim=2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(y.transpose(1, 2).reshape(n, length, WIDTH))
        return x + self.mlp(x), (k, v)


class Transformer(nn.Module):
    """Use an identical decoder for one-shot answers and explicit traces."""

    def __init__(self, scratchpad: bool):
        super().__init__()
        self.scratchpad = scratchpad
        self.keys = nn.Embedding(SLOTS + 1, WIDTH)
        self.values = nn.Embedding(CLASSES, WIDTH)
        self.ops = nn.Embedding(12, WIDTH)
        self.previous = nn.Embedding(CLASSES + 1, WIDTH)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, CLASSES))
        freq = torch.exp(torch.arange(0, WIDTH, 2) * (-math.log(10000.) / WIDTH))
        self.register_buffer("freq", freq)

    def layout(self, task: str, batch: Batch):
        length, depth = batch.keys.size(1), batch.ops.size(1)
        index = torch.arange(length + depth)
        angles = index[:, None] * self.freq
        pos = 0.1 * torch.cat((angles.sin(), angles.cos()), dim=-1)
        bias = torch.full((len(index), len(index)), -torch.inf).triu(1)
        if task == "C":
            # On clean stacks this is the original reflected diagonal.
            # Duplicates get the same bonus, never displacing the original.
            query = index[:depth].flip(0)
            match = query[:, None] == batch.keys[:, None, :]
            bias = bias.expand(batch.keys.size(0), 1, -1, -1).clone()
            bias[:, 0, length:, :length].masked_fill_(match, 10.)
        keys = batch.keys if task != "C" else torch.full_like(batch.keys, SLOTS)
        records = self.keys(keys) + pos[:length]
        steps = self.ops(batch.ops + OP_OFFSET[task]) + pos[length:]
        return records, steps, bias

    def decode(self, x: Tensor, bias: Tensor, cache=None):
        saved = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, bias, None if cache is None else cache[i])
            saved.append(kv)
        return x, saved

    def copy_logits(self, records: Tensor, bias: Tensor) -> Tensor:
        # One parallel causal pass writes the push tokens onto a discrete
        # tape. Drop its KV cache so only the emitted words survive.
        size = records.size(1)
        hidden, _ = self.decode(records, bias[..., :size, :size])
        return self.head(hidden)

    def loss(self, task: str, batch: Batch, trace: Tensor, copies: Tensor) -> Tensor:
        if not self.scratchpad:
            return F.cross_entropy(self(task, batch), trace[:, -1])
        records, steps, bias = self.layout(task, batch)
        facts = records + self.values(batch.values)
        copy_loss = 0.
        if task == "C":
            logits = self.copy_logits(facts, bias)
            copy_loss = F.cross_entropy(logits.flatten(0, 1), copies.flatten())
            facts = records + self.values(copies)
        previous = torch.cat((batch.start[:, None], trace[:, :-1]), dim=1)
        x = torch.cat((facts, steps + self.previous(previous)), dim=1)
        hidden, _ = self.decode(x, bias)
        logits = self.head(hidden[:, -steps.size(1):])
        return copy_loss + F.cross_entropy(logits.flatten(0, 1), trace.flatten())

    def forward(self, task: str, batch: Batch) -> Tensor:
        records, steps, bias = self.layout(task, batch)
        facts = records + self.values(batch.values)
        if not self.scratchpad:
            previous = torch.full_like(batch.ops, CLASSES)
            previous[:, 0] = batch.start
            x = torch.cat((facts, steps + self.previous(previous)), dim=1)
            hidden, _ = self.decode(x, bias)
            return self.head(hidden[:, -1])

        if task == "C":
            tape = self.copy_logits(facts, bias).argmax(-1)
            facts = records + self.values(tape)
        length = facts.size(1)
        _, cache = self.decode(facts, bias[..., :length, :length])
        token = batch.start
        for i, step in enumerate(steps.unbind(1), start=length):
            x = (step + self.previous(token))[:, None]
            hidden, cache = self.decode(x, bias[..., i:i+1, :i+1], cache)
            logits = self.head(hidden[:, 0])
            token = logits.argmax(-1)
        return logits
