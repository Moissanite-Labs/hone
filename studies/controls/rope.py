"""Weight-only RoPE controls for two byte budgets, with explicit byte streams."""

from dataclasses import dataclass
from math import ceil

import numpy as np
import torch

from honex.rope import Rope


@dataclass(frozen=True)
class Format:
    d: int
    width: int
    bits: int
    scalar: str
    nbytes: int

    def group(self, name: str, cols: int) -> int:
        if self.bits == 8:
            return cols
        if self.d == 112 and name.startswith("blocks."):
            return 28
        return 16


FORMATS = {
    "small8": Format(64, 258, 8, "<f4", 139536),
    "small2": Format(112, 588, 2, "<f2", 139552),
    "large8": Format(112, 559, 8, "<f2", 414748),
    "large2": Format(192, 920, 2, "<f2", 414720),
}


def _fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squared error over {-3, -1, 1, 3} times one FP16 scale per group."""
    a = np.abs(x.astype(np.float64))
    # For exactly k outer levels, put them on the k largest magnitudes.
    # Optimise the scale for each k, including rounding it to its stored value.
    top = np.sort(a, axis=1)[:, ::-1].cumsum(axis=1)
    dot = top[:, -1:] + 2 * np.pad(top, ((0, 0), (1, 0)))
    norm = x.shape[1] + 8 * np.arange(x.shape[1] + 1)
    scales = (dot / norm).astype("<f2")
    s = scales.astype(np.float64)
    best = np.argmax(s * (2 * dot - norm * s), axis=1)
    scale = scales[np.arange(len(x)), best]
    q = np.where(a > 2 * scale[:, None].astype(np.float64), 3, 1)
    codes = (np.where(x < 0, -q, q) + 3) // 2
    return codes.astype(np.uint8), scale


@torch.no_grad()
def calibrate(model: Rope, windows: torch.Tensor) -> dict[str, np.ndarray]:
    """Uncentred second moments of linear inputs, accumulated in FP64."""
    if windows.ndim != 2 or not windows.numel() or windows.device.type != "cpu":
        raise ValueError("expected a nonempty batch of CPU windows")
    grams = {}
    hooks = []

    def capture(name):
        def accumulate(module, args):
            x = args[0].flatten(0, -2).double()
            grams[name].addmm_(x.T, x)

        return accumulate

    try:
        for name, layer in model.named_modules():
            if isinstance(layer, torch.nn.Linear):
                key = name + ".weight"
                d = layer.in_features
                grams[key] = torch.zeros(d, d, dtype=torch.float64)
                hooks.append(layer.register_forward_pre_hook(capture(key)))
        for batch in windows.split(4):
            model(batch)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: (gram / windows.numel()).numpy() for key, gram in grams.items()}


def _int2(x: np.ndarray, group: int, gram=None) -> tuple[bytes, np.ndarray]:
    rows, cols = x.shape
    codes = np.empty_like(x, dtype=np.uint8)
    scales = np.empty((rows, ceil(cols / group)), dtype="<f2")
    w = x.astype(np.float64)
    if gram is not None:
        ridge = max(0.15 * np.trace(gram) / cols, 1e-12)
        upper = np.linalg.cholesky(np.linalg.inv(gram + ridge * np.eye(cols))).T
    for start in range(0, cols, group):
        end = min(start + group, cols)
        q, scale = _fit(w[:, start:end])
        scales[:, start // group] = scale
        if gram is None:
            codes[:, start:end] = q
            continue
        # GPTQ with the scale held fixed for a whole group. Propagate errors
        # immediately inside the group, then update the remaining groups once.
        s = scale.astype(np.float64)
        errors = np.empty((rows, end - start))
        for j in range(start, end):
            level = np.where(np.abs(w[:, j]) > 2 * s, 3, 1)
            level = np.where(w[:, j] < 0, -level, level)
            codes[:, j] = (level + 3) // 2
            e = (w[:, j] - level * s) / upper[j, j]
            errors[:, j - start] = e
            w[:, j + 1 : end] -= e[:, None] * upper[j, j + 1 : end]
        w[:, end:] -= errors @ upper[start:end, end:]
    u = codes.reshape(-1, 4)
    packed = u[:, 0] | (u[:, 1] << 2) | (u[:, 2] << 4) | (u[:, 3] << 6)
    return packed.tobytes(), scales


@torch.no_grad()
def pack(model: Rope, fmt: str, grams=None) -> bytes:
    spec = FORMATS[fmt]
    if (
        model.emb.embedding_dim != spec.d
        or len(model.blocks) != 2
        or any(b.heads != 4 or b.up.out_features != spec.width for b in model.blocks)
    ):
        raise ValueError(f"model does not match {fmt}")
    buf = bytearray()
    for name, p in model.named_parameters():
        x = p.float().cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"non-finite parameter {name}")
        if x.ndim == 1:
            stored = x.astype(spec.scalar)
        elif spec.bits == 8:
            peak = np.abs(x).max(axis=1, keepdims=True)
            stored = np.where(peak > 1e-30, peak / 127, 1).astype(spec.scalar)
            stored[stored == 0] = 1
            q = np.rint(x * (1 / stored.astype(np.float32))).clip(-127, 127)
            if name != "emb.weight":
                q += 128
            buf.extend(q.astype("i1" if name == "emb.weight" else "u1").tobytes())
        else:
            gram = None if grams is None or name == "emb.weight" else grams[name]
            codes, stored = _int2(x, spec.group(name, x.shape[1]), gram)
            buf.extend(codes)
        if not np.isfinite(stored).all():
            raise ValueError(f"scale or gain overflow in {name}")
        buf.extend(stored.tobytes())
    if len(buf) != spec.nbytes:
        raise ValueError(f"model does not match {fmt}")
    return bytes(buf)


@torch.no_grad()
def unpack(blob: bytes, fmt: str) -> Rope:
    spec = FORMATS[fmt]
    if len(blob) != spec.nbytes:
        raise ValueError(f"invalid length for {fmt}")
    pos = 0

    def read(dtype, n):
        nonlocal pos
        arr = np.frombuffer(blob, dtype, n, pos)
        pos += arr.nbytes
        return arr

    with torch.random.fork_rng(devices=[]):
        model = Rope(spec.d, spec.width)
    for name, p in model.named_parameters():
        if p.ndim == 1:
            value = read(spec.scalar, p.numel()).astype(np.float32)
        else:
            rows, cols = p.shape
            if spec.bits == 8:
                q = read("u1", p.numel())
                if name == "emb.weight":
                    q = q.view("i1")
                else:
                    q = q.astype(np.int16) - 128
                if (q == -128).any():
                    raise ValueError("invalid INT8 code")
            else:
                u = read("u1", p.numel() // 4)
                q = ((u[:, None] >> np.arange(0, 8, 2)) & 3) * 2 - 3
            group = spec.group(name, cols)
            scale = read(spec.scalar, rows * ceil(cols / group)).reshape(rows, -1)
            if (scale < 0).any() or (spec.bits == 8 and (scale == 0).any()):
                raise ValueError("invalid scale")
            value = (
                q.reshape(rows, cols).astype(np.float32)
                * scale.repeat(group, 1)[:, :cols]
            )
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite value in {name}")
        p.copy_(torch.from_numpy(value))
    if pos != len(blob):
        raise ValueError("trailing bytes")
    return model.eval()
