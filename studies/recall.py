"""A paired, raw-byte, last-write task using both complete quantised networks."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from honex import packed
from honex.cpu import mix
from honex.rope import Rope
from honex.train import preset
from studies.controls import rope
from studies.fit import StudyModel


def words(rng, n, length, delayed):
    """Four keys, four values. Query tokens use a fifth address.

    Train on unrestricted rewrites. In delay tests, protect the final query's
    key after the initial writes while distractors repeatedly overwrite others.
    """
    keys = rng.integers(4, size=(n, length))
    values = rng.integers(4, size=(n, length))
    query = rng.random((n, length)) < 0.5
    keys[:, :4] = rng.random((n, 4)).argsort(1)
    query[:, :4] = False
    query[:, -1] = True
    if delayed:
        same = (keys == keys[:, -1:]) & ~query
        same[:, :4] = False
        keys[same] = (keys[same] + rng.integers(1, 4, size=same.sum())) % 4
    x = np.where(query, 4 + 5 * keys, keys + 5 * values)
    y = np.full_like(keys, -100)
    for k in range(4):
        writes = np.where((keys == k) & ~query, np.arange(length), 0)
        latest = np.maximum.accumulate(writes, axis=1)
        y = np.where(query & (keys == k), np.take_along_axis(values, latest, axis=1), y)
    return torch.from_numpy(x), torch.from_numpy(y)


def fit(seed, fmt):
    torch.manual_seed(seed)
    if fmt in rope.FORMATS:
        spec = rope.FORMATS[fmt]
        model = Rope(spec.d, spec.width)
    else:
        cfg = preset(fmt, "hone")
        model = StudyModel(cfg.d, cfg.width)
    steps, batch = 256, 8
    x, y = words(np.random.default_rng(seed + 1300), steps * batch, 32, False)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95), fused=True)
    for i, (ids, labels) in enumerate(zip(x.split(batch), y.split(batch))):
        opt.param_groups[0]["lr"] = (
            0.003
            * min(1.0, (i + 1) / 16)
            * (0.55 + 0.45 * math.cos(math.pi * i / steps))
        )
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(ids)[..., :4].reshape(-1, 4), labels.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    if fmt in rope.FORMATS:
        grams = rope.calibrate(model, x[:128]) if fmt.endswith("2") else None
        return rope.pack(model, fmt, grams)
    return packed.pack(model)


@torch.inference_mode()
def measure(seed, fmt, data):
    if fmt in rope.FORMATS:
        model = rope.unpack(data, fmt)
    else:
        model = packed.unpack(data)
        model.mix = mix
    results = []
    for n, length, delayed in [(256, 32, False), (64, 1024, True), (16, 4096, True)]:
        x, y = words(np.random.default_rng(seed + length * 10), n, length, delayed)
        pred = torch.cat(
            [
                model(ids)[:, -1, :4].argmax(-1)
                for ids in x.split(max(1, 1024 // length))
            ]
        )
        results.append(
            {
                "length": length,
                "n": n,
                "correct": (pred == y[:, -1]).sum().item(),
                "inputs": hashlib.sha256(x.numpy().astype("u1").tobytes()).hexdigest(),
            }
        )
    return {
        "seed": seed,
        "fmt": fmt,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fmt", nargs="+", choices=["small", "large", *rope.FORMATS], required=True
    )
    parser.add_argument("--seed", nargs="+", type=int, default=[17, 61, 103])
    parser.add_argument("--out", type=Path, default=Path("build/recall"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seed:
        for fmt in args.fmt:
            data = fit(seed, fmt)
            (args.out / f"{fmt}-{seed}.bin").write_bytes(data)
            row = measure(seed, fmt, data)
            (args.out / f"{fmt}-{seed}.json").write_text(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
