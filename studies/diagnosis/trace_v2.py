"""Replay v2 and intervene on one projection at a time. Uses NumPy only."""

import argparse
import json
from pathlib import Path

import numpy as np

from studies.corpus import T, arrays, blocks, sha
from studies.diagnosis.codec import quantize


def rounded(x, bound=127):
    return np.clip(np.floor(x + 0.5), -bound, bound).astype(np.float32)


def load_weights(blob):
    """The v2 PyTorch flat master layout, in forward units."""
    data = np.frombuffer(blob, "<f4")
    if data.size != 421680 or not np.isfinite(data).all():
        raise ValueError("expected 421,680 finite FP32 parameters")
    cursor = 0

    def take(rows, cols, gain):
        nonlocal cursor
        start = cursor
        cursor += rows * cols
        return data[start:cursor].reshape(rows, cols) * gain

    w = {"embedding": take(256, 120, 32), "gate": take(168, 120, 128)}
    for layer in (0, 1):
        r = take(120, 40, 8)
        w[f"bias{layer}"] = take(1, 120, 32)
        for i, part in enumerate(np.split(r, 3)):
            w[f"transition{layer}.{i}"] = part
        w[f"up{layer}"] = take(688, 120, 128)
        w[f"down{layer}"] = take(120, 688, 128)
    w["out"] = take(256, 120, 128)
    return w


def mix(ids, layer, p):
    """Seven recent and five or nine last-write slots, with five-wire transport."""
    b, t = ids.shape
    wire = np.arange(5)
    swaps = ((ids >> (2 * layer)) % 4)[..., None]
    perm = wire + (wire == swaps) - (wire == swaps + 1)
    stride = 1
    while stride < t:
        perm[:, stride:] = np.take_along_axis(
            perm[:, stride:], perm[:, :-stride], axis=2
        )
        stride *= 2
    marker = (ids >> (2 - layer)) % 5
    source_wire = (perm == marker[..., None]).argmax(2)
    keys = (ids ^ (ids >> 4)) % 9 if layer else ids % 5
    positions = np.arange(t)[None, :]
    result = np.zeros((b, t, 120), dtype=np.float32)
    for slot in range(16 if layer else 12):
        if slot < 7:
            index = np.maximum(positions - slot, -1)
        else:
            index = np.maximum.accumulate(
                np.where(keys == slot - 7, positions, -1), axis=1
            )
        val = np.take_along_axis(ids, index, axis=1)
        old = np.take_along_axis(source_wire, index, axis=1)
        point = np.take_along_axis(perm, old[..., None], axis=2)[..., 0]
        gate = 6 * (layer * 12 + slot) + np.where(val & 32, point, 5)
        result += p["embedding"][val] * p["gate"][gate] * (index >= 0)[..., None]
    return result.reshape(-1, 120) / 128


def hidden(mixes, p, proj, capture=None):
    def tap(name, x):
        if capture is not None:
            capture[name] = x
        return x

    z = 0
    for layer, mixture in enumerate(mixes):
        z = rounded(z + mixture)
        u, d = f"up{layer}", f"down{layer}"
        h = rounded(proj[u](tap(u, z)) / 128).clip(min=0)
        z = rounded(z + proj[d](tap(d, h)) / 128)
        # The strictly block-lower-triangular update settles after three rounds.
        base = z + p[f"bias{layer}"]
        keys = [f"transition{layer}.{i}" for i in range(3)]
        a, b, c = (p[k] for k in keys)
        x = rounded(base[:, :40])
        y = rounded(base[:, 40:80] + tap(keys[0], x) @ a.T / 64)
        last = tap(keys[1], x) @ b.T + tap(keys[2], y) @ c.T
        z = np.concatenate([x, y, rounded(base[:, 80:] + last / 64)], axis=1)
    return tap("out", z)


def snr(signal, error):
    return float(10 * np.log10(np.sum(signal**2) / np.sum(error**2)))


def kurtosis(x):
    y = x - x.mean()
    return float(np.mean(y**4) / np.mean(y**2) ** 2)


def geometry(v):
    s = v.astype(np.float64)
    h = s.T @ s / len(s)
    eig = np.linalg.eigvalsh(h)
    ridge = 0.15 * eig.mean()
    rms = np.sqrt(h.diagonal())
    return {
        "activation_kurtosis": kurtosis(s),
        "max_rms_over_global": float(rms.max() / np.sqrt(eig.mean())),
        "max_rms_channel": int(rms.argmax()),
        "peak_over_rms": float(abs(s).max() / np.sqrt(eig.mean())),
        "mean_energy_share": float(np.sum(s.mean(0) ** 2) / eig.sum()),
        "top_eigen_share": float(eig[-1] / eig.sum()),
        "rank": int((eig > 1e-12 * eig[-1]).sum()),
        "width": len(eig),
        "condition": float(eig[-1] / eig[0]) if eig[0] > 0 else None,
        "ridge_condition": float((eig[-1] + ridge) / (eig[0] + ridge)),
    }


def profile(w, p, projections, x):
    stats = {}
    for name, weights in w.items():
        master = weights.astype(np.float64)
        original = p[name].astype(np.float64)
        m = stats[name] = {
            "master_kurtosis": kurtosis(master),
            "master_to_grid_db": snr(master, original - master),
        }
        if name not in x:
            continue
        s = x[name].astype(np.float64)
        m.update(geometry(s))
        m["saturated_fraction"] = float(np.mean(abs(s) == 127))
        m["grid_output_db"] = snr(s @ master.T, s @ (original - master).T)
        for mode, maps in projections.items():
            if name not in maps or mode == "base":
                continue
            err = maps[name].weight - original
            m[mode] = {
                "weight_db": snr(original, err),
                "output_db": snr(s @ original.T, s @ err.T),
            }
    return stats


def calibration(task):
    data, starts = arrays(task, "train")
    # Subsample on a grid anchored at the beginning of each source file.
    per_file = np.split(starts, np.flatnonzero(np.diff(starts) > 1) + 1)
    grid = np.concatenate([part[::T] for part in per_file])
    ids = np.random.default_rng(711).choice(grid, 64, replace=False)
    return data[ids[:, None] + np.arange(T + 1)], data


def loss(logits, labels):
    z = logits.astype(np.float64) / 4096
    z -= z.max(1, keepdims=True)
    return (np.log(np.exp(z).sum(1)) - z[np.arange(len(z)), labels]).sum() / np.log(2)


def refit(w, base, low):
    """Ridge transfer onto the actual quantised body, prior centred on the head."""
    x, z = base.astype(np.float64), low.astype(np.float64)
    h = z.T @ z / len(z)
    a = 0.15 * np.trace(h) / h.shape[0]
    return (
        w
        + np.linalg.solve(h + a * np.eye(h.shape[0]), (z.T @ (x - z) / len(z)) @ w.T).T
    )


def probes(cal, w, p, proj, freq):
    ids = cal[:, :-1]
    mixes = [mix(ids, layer, p) for layer in (0, 1)]
    x = {}
    s = hidden(mixes, p, proj["base"], x)
    z = hidden(mixes, p, proj["e8"])
    out = p["out"]
    q = proj["e8"]["out"].weight
    if np.any(~np.any(out, axis=1)):
        raise ValueError(
            "the directional split needs a nonzero reference row for each byte"
        )
    ratio = (q * out).sum(1) / (out**2).sum(1)
    row_norms = np.linalg.norm(out, axis=1)
    idx = np.argsort(row_norms, kind="stable")
    sorted_q = quantize(out[idx])
    sorted_i = quantize(out[idx], "int2")
    radial = (ratio[:, None] - 1) * out
    stats = profile(w, p, proj, x)
    for j, mixture in enumerate(mixes):
        reference = mix(ids, j, w)
        stats[f"mix{j}"] = geometry(mixture)
        stats[f"mix{j}"]["grid_output_db"] = snr(reference, mixture - reference)
    for mode in ("e8", "int2"):
        estimate = proj[mode]["out"].weight
        stats["out"][mode].update(
            space_norm_ratio=float(np.linalg.norm(estimate[32]) / row_norms[32]),
            mean_logit_error_space=float((s @ (estimate[32] - out[32])).mean() / 4096),
        )
    stats["out"].update(
        median_seen_norm=float(np.median(row_norms[freq > 0])),
        median_unseen_norm=float(np.median(row_norms[freq == 0])),
        lost_seen_rows=np.flatnonzero((freq > 0) & ~(q != 0).any(axis=1)).tolist(),
        space_parallel_gain=float(ratio[32]),
        space_nonzeros=int(np.count_nonzero(q[32])),
        space_sorted_nonzeros=int(
            np.count_nonzero(sorted_q.weight[np.argsort(idx)[32]])
        ),
    )
    # Right-rotate the first 96 channels, leaving the last 24 alone.
    h = np.array([[1.0]])
    for _ in range(5):
        h = np.block([[h, h], [h, -h]])
    rotation = np.eye(120, dtype=np.float32)
    rotation[:96, :96] = np.kron(np.eye(3), h / np.sqrt(32))
    rotated = quantize(out @ rotation)
    extra = {
        "sorted": lambda a: sorted_q(a)[:, np.argsort(idx)],
        "int2_sorted": lambda a: sorted_i(a)[:, np.argsort(idx)],
        "row": quantize(out, "row"),
        "ridge_row": quantize(refit(out, s, z), "row"),
        "parallel_only": quantize(out + radial, "base"),
        "orthogonal_only": quantize(q - radial, "base"),
        "direct_master": quantize(w["out"]),
        "rotation": lambda a: rotated(a @ rotation),
    }
    for mode in ("e8", "int2"):
        error = proj[mode]["out"].weight - out
        extra[f"{mode}_mean"] = s.mean(0) @ error.T
    return stats, extra


def evaluate(test, p, proj, extra):
    totals = {}

    def add(name, logits):
        totals[name] = totals.get(name, 0.0) + loss(logits, labels)

    for i in range(0, len(test), 32):
        batch = test[i : i + 32]
        labels = batch[:, 1:].ravel()
        mixes = [mix(batch[:, :-1], layer, p) for layer in (0, 1)]
        s = hidden(mixes, p, proj["base"])
        base = proj["base"]["out"]
        original = base(s)
        add("base", original)
        for mode in ("int2", "e8"):
            q = proj[mode]
            z = hidden(mixes, p, q)
            if mode == "e8":
                for name in ("sorted", "row", "ridge_row"):
                    add(f"full_{name}", extra[name](z))
            add(f"{mode}_body", base(z))
            logits = q["out"](s)
            add(f"{mode}_head", logits)
            one = original.copy()
            one[:, 32] = logits[:, 32]
            add(f"{mode}_space_only", one)
            add(f"{mode}_mean_removed", logits - extra[f"{mode}_mean"])
            add(f"{mode}_full", q["out"](z))
        for name in (
            "parallel_only",
            "orthogonal_only",
            "direct_master",
            "rotation",
            "sorted",
            "row",
            "int2_sorted",
        ):
            add(f"head_{name}", extra[name](s))
    return {k: float(v / (len(test) * 128)) for k, v in totals.items()}


def run(root, task, seed):
    blob = (root / f"{task}-h-{seed}.f32").read_bytes()
    w = load_weights(blob)
    p = {k: rounded(v, 1 if k.startswith("transition") else 127) for k, v in w.items()}
    proj = {
        mode: {
            k: quantize(v, mode)
            for k, v in p.items()
            if k.startswith(("up", "down", "out"))
        }
        for mode in ("base", "int2", "e8")
    }
    train, raw = calibration(task)
    stats, extra = probes(train, w, p, proj, np.bincount(raw, minlength=256))
    test = blocks(task, "test")
    scores = evaluate(test, p, proj, extra)
    return {
        "task": task,
        "seed": seed,
        "master_sha256": sha(blob),
        "train_sha256": sha(train.tobytes()),
        "test_sha256": sha(test.tobytes()),
        "targets": len(test) * 128,
        "bpb": scores,
        "profile": stats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--task", choices=("text", "code"), nargs="+", default=("text", "code")
    )
    parser.add_argument("--seed", type=int, nargs="+", default=(17, 61, 103))
    args = parser.parse_args()
    results = []
    for seed in args.seed:
        for task in args.task:
            result = run(args.root, task, seed)
            print(task, seed, result["bpb"], flush=True)
            results.append(result)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
