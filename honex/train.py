"""Single-device training on raw bytes with matched sampling and restartable AdamW."""

import argparse
import hashlib
import json
import math
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .export import ModelConfig, save_pretrained

# d, Hone-X FF width, layers, RoPE heads, RoPE FF width, peak learning rate.
# RoPE keeps the same depth and d. Use a nearby multiple of 8 for the GPU widths.
PRESETS = {
    "small": (120, 460, 2, 4, 281, 0.003),
    "large": (192, 1444, 2, 4, 1133, 0.003),
    "10m": (384, 1536, 8, 6, 840, 0.0006),
    "50m": (768, 3096, 10, 12, 1696, 0.0004),
    "150m": (1152, 5200, 12, 18, 3096, 0.0003),
}


def preset(name, arch):
    d, width, depth, heads, rope_width, _ = PRESETS[name]
    if arch == "rope":
        return ModelConfig(arch, d, rope_width, depth, heads)
    return ModelConfig(arch, d, width, depth)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--arch",
        choices=["hone", "hone-persistent", "rope"],
        help="defaults to hone-persistent for new runs and the saved route on resume",
    )
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--lr", type=float, help="override the preset peak learning rate")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--nvml", action="store_true")
    a = p.parse_args(argv)
    if a.lr is None:
        a.lr = PRESETS[a.preset][-1]
    if min(a.steps, a.batch, a.accum, a.context, a.log_every, a.save_every) <= 0:
        p.error("step counts, batch, accumulation and context must be positive")
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("learning rate must be finite and positive")
    if a.device == "cpu" and (a.nvml or a.bf16):
        p.error("--nvml and --bf16 require --device cuda")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if a.bf16 and not torch.cuda.is_bf16_supported():
        p.error("BF16 unavailable")
    return a


def _corpus(path, context):
    n = path.stat().st_size
    if n <= context:
        raise ValueError("each split must contain at least context + 1 bytes")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            digest.update(block)
    return torch.from_file(str(path), size=n, dtype=torch.uint8), digest.hexdigest()


def _loss(model, batch):
    logits = model(batch[:, :-1])
    return F.cross_entropy(
        logits.flatten(0, 1).float(), batch[:, 1:].reshape(-1), reduction="sum"
    )


@torch.inference_mode()
def evaluate(model, data, context, batch_size, device):
    """Score every full block exactly once, carrying one boundary input byte."""
    was_training = model.training
    model.eval()
    blocks = data.unfold(0, context + 1, context)
    nats = torch.zeros((), dtype=torch.float64, device=device)
    for i in range(0, len(blocks), batch_size):
        batch = blocks[i : i + batch_size].to(device, dtype=torch.long)
        nats += _loss(model, batch)
    model.train(was_training)
    count = len(blocks) * context
    return {"valid_bpb": nats.item() / (math.log(2) * count), "valid_tokens": count}


@contextmanager
def _energy_meter(enabled):
    """Use the physical card's millijoule counter, respecting visible-device remapping."""
    if not enabled:
        yield None
        return
    import pynvml as nv

    nv.nvmlInit()
    try:
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        if not uuid.startswith(("GPU-", "MIG-")):
            uuid = "GPU-" + uuid
        handle = nv.nvmlDeviceGetHandleByUUID(uuid)
        yield lambda: nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    finally:
        nv.nvmlShutdown()


def _snapshot(device, meter):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter(), meter() if meter else None


def _checkpoint(path, **state):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def _log(**metrics):
    print(json.dumps(metrics, allow_nan=False), flush=True)


def main(argv=None):
    a = parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    checkpoint = a.out / "resume.pt"
    if not a.resume and any(a.out.iterdir()):
        raise FileExistsError("choose an empty output directory or use --resume")
    train, train_sha = _corpus(a.train, a.context)
    valid, valid_sha = _corpus(a.valid, a.context)
    if train_sha == valid_sha:
        raise ValueError("identical training and validation data")
    if a.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if a.arch is None:
            a.arch = state["settings"]["config"]["arch"]
    cfg = preset(a.preset, a.arch or "hone-persistent")
    settings = {
        "config": asdict(cfg),
        "steps": a.steps,
        "context": a.context,
        "batch": a.batch,
        "accum": a.accum,
        "lr": a.lr,
        "seed": a.seed,
        "train_sha256": train_sha,
        "valid_sha256": valid_sha,
        "bf16": a.bf16,
        "compile": a.compile,
        "device": a.device,
    }
    torch.manual_seed(a.seed)
    sampler = torch.Generator().manual_seed(a.seed)
    model = cfg.build().to(a.device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=a.lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=a.device == "cuda",
    )
    start = 0
    if a.resume:
        if state["settings"] != settings:
            raise ValueError(
                "resume requires the same data, architecture and training settings"
            )
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        sampler.set_state(state["sampler"])
        start = state["step"]
        del state
    net = torch.compile(model) if a.compile else model
    tokens = a.batch * a.accum * a.context
    offsets = torch.arange(a.context + 1)
    _log(
        **settings,
        parameters=sum(p.numel() for p in model.parameters()),
        train_tokens_per_step=tokens,
        start_step=start,
        torch_version=torch.__version__,
    )
    with _energy_meter(a.nvml) as meter:
        t0, mj0 = _snapshot(a.device, meter)
        prev = start
        joules = 0.0
        nats = torch.zeros((), device=a.device)
        for step in range(start + 1, a.steps + 1):
            warmup = min(1.0, step / (0.06 * a.steps))
            lr = (
                a.lr * warmup * (0.55 + 0.45 * math.cos(math.pi * (step - 1) / a.steps))
            )
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            starts = torch.randint(
                len(train) - a.context, (a.accum, a.batch, 1), generator=sampler
            )
            batches = train[starts + offsets].to(a.device, dtype=torch.long)
            for batch in batches.unbind():
                with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.bf16):
                    loss = _loss(net, batch)
                (loss / tokens).backward()
                nats += loss.detach()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            save = step % a.save_every == 0 or step == a.steps
            if step % a.log_every and not save:
                continue
            t1, mj1 = _snapshot(a.device, meter)
            elapsed = t1 - t0
            count = (step - prev) * tokens
            metrics = {
                "step": step,
                "lr": lr,
                "train_tokens": step * tokens,
                "train_bpb": nats.item() / (count * math.log(2)),
                "train_tokens_s": count / elapsed,
            }
            if meter:
                energy = (mj1 - mj0) / 1000
                if energy < 0:
                    raise RuntimeError("NVML energy counter reset")
                joules += energy
                metrics.update(
                    nvml_avg_power_w=energy / elapsed,
                    energy_wh_run=joules / 3600,
                    energy_j_per_tok=energy / count,
                    energy_tok_per_j=count / energy if energy else None,
                )
            if save:
                metrics.update(evaluate(model, valid, a.context, a.batch, a.device))
                _checkpoint(
                    checkpoint,
                    settings=settings,
                    step=step,
                    sampler=sampler.get_state(),
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                )
            _log(**metrics)
            prev = step
            nats.zero_()
            t0, mj0 = _snapshot(a.device, meter)
    save_pretrained(model, cfg, a.out)


if __name__ == "__main__":
    main()
