"""CPU graph traversal and four-way stream retrieval with held-out reset bursts."""

import argparse
from binascii import crc_hqx
import csv
from functools import reduce
import json
from operator import xor
from pathlib import Path
import sys

import torch
from torch import Tensor, nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT.parents[1]))

from studies.latent_core.latent import Hybrid, Recurrent
from studies.latent_core.study import BURST, N, conditions, extra_stacks
from studies.latent_core.tasks import Batch, sample
from studies.latent_core.train import SEEDS, configure, train
from studies.latent_core.transformer import Transformer, WIDTH

ID = tuple(range(8, 33))
OOD = (64, 256, 1024)
ARMS = ("CoT", "GRU", "Z256", "XOR", "CRC16", "FNV16-word", "FNV16", "Slots-8", "GT-A8")
DRAWS = 32
EVAL = 16


def permutation_scan(images: Tensor) -> Tensor:
    """Inclusive products in stream order, including non-power-of-two lengths."""
    offset = 1
    while offset < images.size(1):
        left, right = images[:, :-offset], images[:, offset:]
        images = torch.cat((images[:, :offset], left.gather(-1, right)), dim=1)
        offset *= 2
    return images


def graph(depth: int, n: int, rng: torch.Generator, burst: int = BURST):
    """Pair the original B sampler with arbitrary numbers of wrong edge writes."""
    if burst < 0:
        raise ValueError("Expected a nonnegative burst")
    batch, trace = sample("B", depth, n, rng)
    index = torch.arange(burst) % 8
    keys = batch.keys[:, index]
    values = batch.values[:, index] ^ (1 + torch.arange(burst) % 3)
    return Batch(torch.cat((batch.keys, keys), 1), torch.cat((batch.values, values), 1),
                 batch.start, batch.ops), trace


def retrieval(depth: int, n: int, rng: torch.Generator, burst: int = BURST):
    """Return (query, shuffled candidates) and the matching candidate index.

    Byte length before the common suffix is depth. All three foils modify a
    window at the same even offset. FNV16-word receives big-endian 16-bit
    words; FNV16 receives individual bytes matching the C benchmark.
    """
    if depth < 8 or burst < 0:
        raise ValueError("Expected depth >= 8 and a nonnegative burst")
    query = torch.randint(256, (n, depth), generator=rng)
    pos = (depth - 4) // 4 * 2
    query[:, pos+1] = query[:, pos] ^ torch.randint(1, 256, (n,), generator=rng)
    words = query[:, None].repeat(1, 4, 1)
    words[:, 1, pos:pos+2] = query[:, pos:pos+2].flip(1)
    # Generator x^16 + x^12 + x^5 + 1, shifted into a three-byte window.
    words[:, 2, pos:pos+3] ^= torch.tensor([1, 0x10, 0x21])
    words[:, 3, pos:pos+4:2] ^= 0x80
    order = torch.rand((n, 4), generator=rng).argsort(1)
    candidates = words[torch.arange(n)[:, None], order]
    streams = torch.cat((query[:, None], candidates), 1)
    suffix = torch.tensor(list(b"ABCDEFGIL"))[torch.arange(burst) % 9]
    return torch.cat((streams, suffix.expand(n, 5, -1)), -1), order.argmin(1)


def fnv16(data: bytes) -> int:
    """Byte-at-a-time FNV-1a with the low 16 bits of the FNV-32 constants."""
    h = 0x9DC5
    for b in data:
        h = ((h ^ b) * 0x193) & 0xFFFF
    return h


def fnv16_word(data: bytes) -> int:
    """FNV-1a with 16-bit tokens. A trailing single byte is zero-padded."""
    h = 0x9DC5
    it = iter(data)
    for hi in it:
        h = ((h ^ (hi << 8) ^ next(it, 0)) * 0x193) & 0xFFFF
    return h


def register(arm: str, stream: Tensor) -> Tensor:
    """Independent reference reducers for the fixed control arms."""
    if arm == "Slots-8":
        # One write per position, address i modulo 8, first write wins.
        return stream[:, :8]
    if arm == "Z256":
        return (stream.sum(1) & 255)[:, None]
    reducer = {"XOR": lambda p: reduce(xor, p), "CRC16": lambda p: crc_hqx(p, 0),
               "FNV16-word": fnv16_word, "FNV16": fnv16}[arm]
    return torch.tensor([reducer(bytes(row)) for row in stream.tolist()])[:, None]


def bits(words: Tensor, width: int) -> Tensor:
    return ((words[..., None] >> torch.arange(width)) & 1).float().flatten(-2)


class CayleyHybrid(Hybrid):
    """Share the learned cell and answer projection across tasks."""

    def __init__(self, arm: str = "GT-A8"):
        super().__init__()
        self.arm = arm
        if arm in ("GT-A8", "GT-A12"):
            group = arm.split("-")[1].lower()
            table = json.loads((ROOT / "cert_summary.json").read_text())[group]["generators"]
            self.register_buffer("table", torch.tensor(table), persistent=False)

    def edge_logits(self, batch: Batch) -> Tensor:
        # Evaluate the learned router and transition on each color/source pair
        # once. The scan composes their discrete predictions, including errors.
        n = batch.keys.size(0)
        edges = self.bind(*batch[:2]).view(2*n, 4, 32)
        weights = (self.codes @ self.node_keys).softmax(-1)
        read = weights @ edges
        state = self.codes.expand_as(read)
        mode = self.mode.weight[2].expand_as(read)
        hidden = self.cell(torch.cat((state, read, state * read, mode), -1))
        return self.answer(hidden).view(n, 2, 4, 4)

    def path(self, batch: Batch) -> Tensor:
        if self.arm not in ("GT-A8", "GT-A12", "Slots-8"):
            # All graph facts are available via first-write binding. Replace
            # the instruction stream with the control register's final state.
            bank = self.bind(*batch[:2])[..., :4].flatten(1)
            code = bits(register(self.arm, batch.ops), 16).repeat(1, 2)
            features = torch.cat((bank, self.codes[batch.start], code,
                                  self.mode.weight[2].expand_as(code)), 1)
            return self.answer(self.cell(features))
        logits = self.edge_logits(batch)
        row = torch.arange(batch.ops.size(0))
        if batch.ops.size(1) == 1:
            return logits[row, batch.ops[:, 0], batch.start]
        maps = logits.argmax(-1)[row[:, None], batch.ops]
        # Graph walks act on the left, so compose the maps in reverse order.
        prev = permutation_scan(maps.flip(1)[:, 1:])[:, -1]
        node = prev[row, batch.start]
        return logits[row, batch.ops[:, -1], node]

    def forward(self, task: str, batch) -> Tensor:
        if task == "B+":
            return self.path(batch)
        if task != "D+":
            return super().forward(task, batch)
        streams = batch.flatten(0, 1)
        if self.arm in ("GT-A8", "GT-A12"):
            states = permutation_scan(self.table[streams])[:, -1]
            code = bits(states, 4)
        elif self.arm == "Slots-8":
            code = bits(register(self.arm, streams), 8)
        else:
            code = bits(register(self.arm, streams), 16)
        # Compare only terminal representations. Folding to 32 features
        # after taking absolute differences prevents cancellation.
        code = code.view(-1, 5, code.size(-1))
        delta = (code[:, :1] - code[:, 1:]).abs()
        if delta.size(-1) == 16:
            delta = delta.repeat(1, 1, 2)
        elif delta.size(-1) > 32:
            delta = delta[..., :32] + F.pad(delta[..., 32:], (0, 64 - delta.size(-1)))
        return self.answer(self.cell(delta.flatten(1)))


class SequenceModel(nn.Module):
    """Reuse the original GRU or scratchpad decoder and its graph objective."""

    def __init__(self, arm: str):
        super().__init__()
        self.base = Recurrent() if arm == "GRU" else Transformer(True)
        self.byte = nn.Linear(8, WIDTH)
        self.readout = nn.Linear(4, 4)

    def forward(self, task: str, batch) -> Tensor:
        if task == "B+":
            return self.base("B", batch)
        return self.retrieve(batch)[0]

    def retrieve(self, batch, order=None):
        stream = batch.flatten(0, 1)
        copy_loss = 0.
        x = self.byte(bits(stream[..., None], 8))
        if isinstance(self.base, Recurrent):
            _, hidden = self.base.gru(x)
            final = hidden[0]
        else:
            length = stream.size(1)
            angles = torch.arange(length)[:, None] * self.base.freq
            x = x + 0.1 * torch.cat((angles.sin(), angles.cos()), dim=-1)
            bias = torch.full((length, length), -torch.inf).triu(1)
            # As on the original copy task, emit a discrete tape in parallel.
            # Retain the source bytes too, since the tape holds only two bits.
            logits = self.base.copy_logits(x, bias)
            if order is None:
                tape = logits.argmax(-1)
            else:
                # Teacher force two low bits, shuffled with the label for nulls.
                tape = (batch[order] & 3).flatten(0, 1)
                copy_loss = F.cross_entropy(logits.flatten(0, 1), tape.flatten())
            final = self.base.decode(x + self.base.values(tape), bias)[0][:, -1]
        code = final.view(-1, 5, final.size(-1))
        return self.readout((code[:, :1] - code[:, 1:]).abs().sum(-1)), copy_loss


def fit(arm: str, seed: int, shuffled: bool = False, pretrained=None):
    """Adapt on lengths 8..32 with all three foils. Hold out reset writes."""
    torch.random.default_generator.manual_seed(seed)
    learned = arm in ("CoT", "GRU")
    model = SequenceModel(arm) if learned else CayleyHybrid(arm)
    if pretrained is None:
        pretrained = train(arm.lower() if learned else "hybrid", seed, shuffled).state_dict()
    (model.base if learned else model).load_state_dict(pretrained)
    rng = torch.Generator().manual_seed(seed + 3000)
    null = torch.Generator().manual_seed(seed + 4000)
    old = torch.Generator().manual_seed(seed + 5000)
    old_null = torch.Generator().manual_seed(seed + 6000)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0008 if not learned else 0.004,
                            foreach=False)
    for depth in ID * 2:
        batch, trace = graph(depth, DRAWS, rng, 0)
        words, label = retrieval(depth, DRAWS, rng, 0)
        order = torch.arange(DRAWS)
        if shuffled:
            trace = trace[torch.randperm(DRAWS, generator=null)]
            order = torch.randperm(DRAWS, generator=null)
            label = label[order]
        opt.zero_grad(set_to_none=True)
        if learned:
            loss = model.base.loss("B", batch, trace, batch.values)
        elif arm in ("GT-A8", "GT-A12", "Slots-8"):
            previous = torch.cat((batch.start[:, None], trace[:, :-1]), 1)
            logits = model.edge_logits(batch)[torch.arange(DRAWS)[:, None], batch.ops, previous]
            loss = F.cross_entropy(logits.flatten(0, 1), trace.flatten())
        else:
            loss = F.cross_entropy(model("B+", batch), trace[:, -1])
        if learned:
            logits, copy_loss = model.retrieve(words, order)
            loss = loss + copy_loss + F.cross_entropy(logits, label)
        else:
            loss = loss + F.cross_entropy(model("D+", words), label)
            # Rehearse both old tasks that share this cell to limit forgetting.
            for task in ("A", "C"):
                legacy, expected = sample(task, 6, DRAWS, old)
                if shuffled:
                    expected = expected[torch.randperm(DRAWS, generator=old_null)]
                loss = loss + 10 * model.loss(task, legacy, expected, legacy.values)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(arm: str, seed: int, model, null):
    params = sum(p.numel() for p in model.parameters())
    if abs(params - 30012) > 0.05 * 30012:
        raise RuntimeError(f"Parameter budget exceeded for {arm}")

    def row(task, depth, burst, batch, target):
        hits = (model(task, batch).argmax(-1) == target).sum().item()
        null_hits = (null(task, batch).argmax(-1) == target).sum().item()
        return dict(seed=seed, arm=arm, params=params, task=task, depth=depth, burst=burst,
                    n=target.numel(), hits=hits, null_hits=null_hits)

    for depth in ID + OOD:
        rng = torch.Generator().manual_seed(100000 * seed + depth)
        batch, trace = graph(depth, EVAL, rng)
        words, target = retrieval(depth, EVAL, rng)
        yield row("B+", depth, BURST, batch, trace[:, -1])
        yield row("D+", depth, BURST, words, target)
    if arm == "GT-A8":
        for task, depth, burst in (*conditions(), *extra_stacks()):
            rng = torch.Generator().manual_seed(10000 * seed + 100 * ord(task) + depth)
            batch, trace = sample(task, depth, N, rng, burst)
            yield row(task, depth, burst, batch, trace[:, -1])


def run():
    configure()
    for seed in SEEDS:
        shared = [train("hybrid", seed, null).state_dict() for null in (False, True)]
        for arm in ARMS:
            states = [None, None] if arm in ("CoT", "GRU") else shared
            yield from evaluate(arm, seed, fit(arm, seed, False, states[0]),
                                fit(arm, seed, True, states[1]))


@torch.no_grad()
def check_graph():
    configure()
    with torch.enable_grad():
        model = fit("GT-A8", SEEDS[0])
    words, _ = retrieval(64, 8, torch.Generator().manual_seed(1700))
    expected = model("D+", words)
    report = torch._dynamo.explain(model)("D+", words)
    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    error = (compiled("D+", words) - expected).abs().max().item()
    if (report.graph_count, report.graph_break_count) != (1, 0) or not error < 1e-5:
        raise RuntimeError(f"Graph check failed with {error}, {report.break_reasons}")
    return dict(graphs=report.graph_count, breaks=report.graph_break_count, max_abs=error,
                shape=list(words.shape), arm="GT-A8", seed=SEEDS[0], torch=torch.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile", action="store_true")
    if parser.parse_args().compile:
        print(json.dumps(check_graph(), indent=2))
        return
    rows = run()
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=first, lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)


if __name__ == "__main__":
    main()
