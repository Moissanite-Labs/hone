"""Reproduce the CPU byte study with deterministic starts and packed evaluation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from honex.cpu import mix
from honex.model import HoneX
from honex.packed import pack, unpack
from honex.train import preset

from .corpus import T, arrays, blocks


class StudyModel(HoneX):
    mix = staticmethod(mix)


def train(model, task, seed):
    data, starts = arrays(task, "train")
    steps = 1400
    selected = np.random.default_rng(9173 + seed).choice(starts, size=(steps, 4))
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    model.train()
    for i, start in enumerate(selected):
        batch = torch.from_numpy(data[start[:, None] + np.arange(T + 1)].astype("i8"))
        opt.param_groups[0]["lr"] = (
            0.003
            * min(1.0, (i + 1) / (steps * 0.06))
            * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        )
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].flatten()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return hashlib.sha256(selected.tobytes()).hexdigest()


@torch.no_grad()
def score(model, task, split, reference=None):
    losses = []
    for batch in torch.from_numpy(blocks(task, split).astype("i8")).split(8):
        inputs = batch[:, :-1]
        y = model(inputs)
        if reference is not None:
            torch.testing.assert_close(y, reference(inputs), rtol=0, atol=0)
        losses.append(
            F.cross_entropy(y.flatten(0, 1), batch[:, 1:].flatten(), reduction="none")
        )
    loss = torch.cat(losses).double().mean() / math.log(2)
    if not torch.isfinite(loss):
        raise ValueError("nonfinite evaluation")
    return loss.item(), sum(len(v) for v in losses)


def evaluate(model, task, scale, seed, starts, out):
    raw = pack(model)
    restored = unpack(raw)
    if pack(restored) != raw:
        raise ValueError("unstable packing")
    # Both paths consume the same bytes. Use the ordered route during CPU scoring.
    restored.mix = mix
    valid, _ = score(restored, task, "val", model.eval())
    test, targets = score(restored, task, "test")
    row = {
        "task": task,
        "scale": scale,
        "seed": seed,
        "starts": starts,
        "params": sum(p.numel() for p in model.parameters()),
        "bytes": len(raw),
        "packed_sha256": hashlib.sha256(raw).hexdigest(),
        "targets": targets,
        "valid_bpb": valid,
        "test_bpb": test,
    }
    prefix = out / f"{task}-{scale}-{seed}"
    prefix.with_suffix(".hx").write_bytes(raw)
    prefix.with_suffix(".json").write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", choices=["small", "large"], required=True)
    parser.add_argument("--task", choices=["text", "code"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", default=Path("build/models"), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    cfg = preset(args.scale, "hone")
    model = StudyModel(cfg.d, cfg.width)
    starts = train(model, args.task, args.seed)
    evaluate(model, args.task, args.scale, args.seed, starts, args.out)


if __name__ == "__main__":
    main()
