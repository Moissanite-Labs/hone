"""Offline reconstruction of the two v2 quantisers, in integer-forward units."""

from dataclasses import dataclass

import numpy as np

# Absolute patterns of the 31,361 allowed doubled E8 vectors. Ordering resolves ties.
ORBITS = (
    (),
    (2, 2),
    (1,) * 8,
    (4,),
    (2,) * 4,
    (3,) + (1,) * 7,
    (4, 2, 2),
    (6, 2),
    (8,),
    (2,) * 6,
    (3, 3) + (1,) * 6,
    (4, 4),
    (4,) + (2,) * 4,
    (2,) * 8,
    (5,) + (1,) * 7,
    (3,) * 3 + (1,) * 5,
    (6, 2, 2, 2),
)
PATTERNS = np.array([p + (0,) * (8 - len(p)) for p in ORBITS], dtype=np.float64)
NORMS = (PATTERNS**2).sum(1)
ODD = np.flatnonzero(PATTERNS[:, 0] % 2)


def lattice(groups, valid, half=False):
    """Choose Euclidean nearest codes by sorted dot products and sign correction."""
    n, width = groups.shape
    blocks = groups.reshape(-1, 8)
    order = np.argsort(-np.abs(blocks), axis=1, kind="stable")
    mag = np.take_along_axis(np.abs(blocks), order, axis=1)
    signs = np.where(blocks < 0, -1, 1)
    dots = mag @ PATTERNS.T
    bad = ((signs < 0).sum(1)[:, None] + PATTERNS[ODD].sum(1) // 2) % 2
    # On odd orbits the smallest magnitude is one. Flip it to enforce sum % 4 == 0.
    dots[:, ODD] -= bad * (2 * mag[:, -1:])
    dots = dots.reshape(n, width // 8, -1)

    def fit(scale):
        ids = (2 * dots - NORMS * scale[:, None, None]).argmax(-1)
        cross = np.take_along_axis(dots, ids[..., None], axis=2)[..., 0].sum(1)
        sq = NORMS[ids].sum(1)
        return ids, (2 * cross - sq * scale) * scale, cross / np.maximum(sq, 1)

    mean = np.abs(groups).sum(1) / valid.sum(1)
    mean[mean == 0] = 1
    grid = np.arange(36, 149, 8)[:, None] / 100 * mean
    best = np.stack([fit(s)[1] for s in grid]).argmax(0)
    scale = grid[best, np.arange(n)]
    for _ in range(4):
        updated = fit(scale)[2]
        scale = np.where(updated > 0, updated, scale)
    scale = scale.astype(np.float16 if half else np.float32).astype(np.float32)
    ids = fit(scale.astype(np.float64))[0].ravel()
    codes = np.empty_like(signs)
    np.put_along_axis(codes, order, PATTERNS[ids], axis=1)
    codes *= signs
    bad = np.flatnonzero(codes.sum(1) % 4)
    codes[bad, order[bad, -1]] *= -1
    return codes.reshape(n, width), scale


def scalar(groups, valid):
    """Symmetric four-level least squares with the v2 scale search."""
    mag = np.abs(groups)
    mean = mag.sum(1) / valid.sum(1)
    best, scale = np.zeros_like(mean), np.ones_like(mean)
    for factor in np.linspace(0.3, 1.4, 12):
        s = factor * mean
        for _ in range(4):
            levels = np.where(mag > 2 * s[:, None], 3, 1) * valid
            cross = (mag * levels).sum(1)
            s = cross / (levels**2).sum(1)
            scale = np.where(cross * s > best, s, scale)
            best = np.maximum(best, cross * s)
    scale = scale.astype(np.float32)
    codes = np.where(mag > 2 * scale[:, None], 3, 1) * np.where(groups < 0, -1, 1)
    return codes, scale


@dataclass
class Projection:
    weight: np.ndarray
    parts: list

    def __call__(self, x):
        # Preserve integer partial sums and binary32 addition order at group cuts.
        if not self.parts:
            return x @ self.weight.T
        out = 0
        for part, scale in self.parts:
            out = out + (x @ part.T) * scale
        return out


def quantize(w, mode="e8"):
    if mode == "base":
        return Projection(w, [])
    if mode not in ("int2", "e8", "row"):
        raise ValueError(mode)
    width = w.shape[1] if mode == "row" else 1024
    if w.shape[1] > width or w.shape[1] % 8:
        raise ValueError("unsupported projection shape")
    padded = np.pad(w.ravel().astype(np.float64), (0, -w.size % width)).reshape(
        -1, width
    )
    valid = np.arange(padded.size).reshape(padded.shape) < w.size
    if mode == "int2":
        codes, scales = scalar(padded, valid)
    else:
        codes, scales = lattice(padded, valid, half=mode == "row")
    codes = codes.ravel()[: w.size].reshape(w.shape).astype(np.float32)
    idx = np.arange(w.size).reshape(w.shape) // width
    parts = []
    for offset in range(1 + np.max(idx[:, -1] - idx[:, 0])):
        group = idx[:, :1] + offset
        parts.append(
            (
                np.where(idx == group, codes, 0),
                scales[group.clip(max=len(scales) - 1)].T,
            )
        )
    return Projection(codes * scales[idx], parts)
