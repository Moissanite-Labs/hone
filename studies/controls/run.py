"""Fit the two-layer RoPE controls and score only reloaded serialisations."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from honex.rope import Rope
from studies.controls.rope import FORMATS, calibrate, pack, unpack
from studies.corpus import T, arrays, blocks, sha

STEPS, BATCH = 1400, 4


def training_data(task, seed):
    raw, offsets = arrays(task, "train")
    starts = np.random.default_rng(9173 + seed).choice(offsets, size=(STEPS, BATCH))
    return raw, starts


def fit(fmt, seed, raw, starts):
    torch.manual_seed(seed)
    spec = FORMATS[fmt]
    model = Rope(spec.d, spec.width)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.003, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    for step, positions in enumerate(starts):
        batch = torch.from_numpy(
            raw[positions[:, None] + np.arange(T + 1)].astype("i8")
        )
        warm = min(1.0, (step + 1) / (STEPS * 0.06))
        opt.param_groups[0]["lr"] = (
            0.003 * warm * (0.55 + 0.45 * math.cos(math.pi * step / STEPS))
        )
        opt.zero_grad(set_to_none=True)
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), batch[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return model.eval()


@torch.inference_mode()
def evaluate(model, windows):
    total = 0.0
    for batch in torch.from_numpy(windows.astype("i8")).split(8):
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, 256), batch[:, 1:].reshape(-1), reduction="none"
        )
        total += loss.double().sum().item()
    return total / (len(windows) * T * math.log(2))


def measure(model, fmt, task, seed, raw, starts, out=None):
    test = blocks(task, "test")
    master = b"".join(
        p.detach().numpy().astype("<f4").tobytes() for p in model.parameters()
    )
    packed = pack(model, fmt)
    decoded = unpack(packed, fmt)
    if out is not None:
        (out / f"{task}-{fmt}-{seed}.bin").write_bytes(packed)
    row = {
        "task": task,
        "seed": seed,
        "fmt": fmt,
        "starts": sha(starts.astype("<i4").tobytes()),
        "params": sum(p.numel() for p in model.parameters()),
        "bytes": len(packed),
        "master_sha256": sha(master),
        "packed_sha256": sha(packed),
        "targets": len(test) * T,
        "fp32_bpb": evaluate(model, test),
        "test_bpb": evaluate(decoded, test),
    }
    if FORMATS[fmt].bits == 2:
        positions = starts[:8].reshape(-1, 1) + np.arange(T)
        windows = torch.from_numpy(raw[positions].astype("i8"))
        packed = pack(model, fmt, calibrate(model, windows))
        row["gptq_sha256"] = sha(packed)
        row["gptq_bpb"] = evaluate(unpack(packed, fmt), test)
        if out is not None:
            (out / f"{task}-{fmt}-{seed}-gptq.bin").write_bytes(packed)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fmt", choices=FORMATS, nargs="+", default=list(FORMATS))
    parser.add_argument(
        "--task", choices=("text", "code"), nargs="+", default=["text", "code"]
    )
    parser.add_argument("--seed", type=int, nargs="+", default=[17, 61, 103])
    parser.add_argument(
        "--out", type=Path, help="retain the packed files in this directory"
    )
    args = parser.parse_args()
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for fmt in args.fmt:
        for task in args.task:
            for seed in args.seed:
                raw, starts = training_data(task, seed)
                model = fit(fmt, seed, raw, starts)
                row = measure(model, fmt, task, seed, raw, starts, args.out)
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
