"""Paired scalar depth and regime-shift experiments. Run with python studies/stability.py."""

import json
import math
import random
from statistics import fmean


def depth(method, gain, rate, drive):
    """Resolve the implicit brake against the current proposal in one step."""
    a = b = c = average = 0.0
    # At z=-1 the nth difference multiplies amplitude by 2**n.
    # h[t] - EMA[t-1] has multiplier 4/3 for an EMA of weight 1/2.
    strength = (
        gain * {"raw": 0, "d1": 1 / 2, "d2": 1 / 4, "d3": 1 / 8, "ema": 3 / 4}[method]
    )
    for perturbation in drive:
        proposal = a + rate * (1 - a) + perturbation
        reference = {
            "raw": proposal,
            "d1": a,
            "d2": 2 * a - b,
            "d3": 3 * (a - b) + c,
            "ema": average,
        }[method]
        h = (proposal + strength * reference) / (1 + strength)
        average = (average + h) / 2
        a, b, c = h, a, b
        yield h


def depth_scores(gain, seed=103, trials=64):
    """Alternate exactly at Nyquist with a second, nearby tone of random phase."""
    rng = random.Random(seed)
    scores = {name: [] for name in ("raw", "d1", "d2", "d3", "ema")}
    for _ in range(trials):
        rate = rng.uniform(0.2, 0.45)
        phase = rng.uniform(0, math.tau)
        frequency = rng.choice((24, 26, 28, 30)) * math.tau / 64
        drive = [
            0.15 * ((-1) ** i + math.cos(frequency * i + phase)) for i in range(256)
        ]
        for name, rows in scores.items():
            clean = list(depth(name, gain, rate, [0.0] * len(drive)))
            stress = list(depth(name, gain, rate, drive))
            # Subtract the paired clean trajectory to exclude slow settling.
            diff = [x - y for x, y in zip(stress[-64:], clean[-64:])]
            energy = fmean(x * x for x in diff)
            ping = abs(fmean(x * (-1) ** i for i, x in enumerate(diff)))
            settled = max(
                (i + 2 for i, x in enumerate(clean) if abs(x - 1) > 0.01), default=1
            )
            rows.append((energy, ping, settled, abs(1 - clean[15])))

    result = {}
    for name, rows in scores.items():
        energy, ping, steps, error = map(fmean, zip(*rows))
        result[name] = {
            "energy": energy,
            "ping": ping,
            "clean_steps": steps,
            "clean_mae16": error,
        }
    raw = result["raw"]
    for row in result.values():
        row["energy_reduction"] = 1 - row["energy"] / raw["energy"]
        row["ping_suppression"] = raw["ping"] / row["ping"]
        row["clean_overhead"] = row["clean_steps"] / raw["clean_steps"] - 1
    return result


def jerk():
    scores = {g: depth_scores(g) for g in (1, 2, 4)}
    # Compare at gain 2. The adjacent gains check sensitivity.
    candidate = scores[2]["d3"]
    passed = all(
        candidate["energy"] < control["energy"]
        and candidate["ping"] <= control["ping"] + 1e-9
        and candidate["clean_mae16"] <= control["clean_mae16"]
        and candidate["clean_steps"] <= control["clean_steps"]
        for name, control in scores[2].items()
        if name != "d3"
    )
    return {"scores": scores, "verdict": "WIN" if passed else "OBSTRUCTION"}


def track(method, gain, observations):
    """Estimate a mean online. Noise has unit standard deviation in every arm."""
    estimate = innovation = 0.0
    slow = 1 / 16
    step = slow
    for t, observation in enumerate(observations, 1):
        error = observation - estimate
        if method == "ashby":
            innovation += error
            if t % 4 == 0:
                # Change gain only on crossing the appropriate hysteresis bound.
                if abs(innovation / 4) > 1.5:
                    step = gain
                elif abs(innovation / 4) < 0.75:
                    step = slow
                innovation = 0.0
        elif method == "adaptive":
            step = slow + (gain - slow) * min(1, max(0, abs(error) - 3))
        elif method == "gradient":
            # SGD on Huber loss. The squared-loss update is exactly the EMA.
            step = gain
            error = min(3, max(-3, error))
        elif method == "ema":
            step = gain
        else:
            raise ValueError(method)
        estimate += step * error
        yield estimate


HORIZON = 64
NULL_LIMIT = 0.30


def shifts(seed, trials):
    rng = random.Random(seed)
    for _ in range(trials):
        start = rng.randrange(32, 48)
        delta = rng.choice((-1, 1)) * rng.uniform(6, 12)
        noise = [rng.gauss(0, 1) for _ in range(start + HORIZON)]
        yield start, delta, noise


def shift_scores(method, gain, cases):
    recovery, null = [], []
    for start, delta, noise in cases:
        shifted = noise[:start] + [x + delta for x in noise[start:]]
        null.extend(list(track(method, gain, noise))[start:])
        post = list(track(method, gain, shifted))[start:]
        # Time of first estimate within 10% that holds for four samples.
        streak = 0
        for t, value in enumerate(post, 1):
            streak = streak + 1 if abs(value - delta) <= 0.1 * abs(delta) else 0
            if streak == 4:
                recovery.append(t - 3)
                break
        else:
            recovery.append(len(post) + 1)
    return {
        "gain": gain,
        "steps": fmean(recovery),
        "misses": recovery.count(HORIZON + 1),
        "null_rmse": math.sqrt(fmean(x * x for x in null)),
    }


def regime(calibration=48, trials=256):
    tune = list(shifts(17, calibration))
    held_out = list(shifts(61, trials))
    rows = {}
    for method in ("ema", "gradient", "adaptive", "ashby"):
        grid = [
            shift_scores(method, g, tune)
            for g in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1)
        ]
        stable = (r for r in grid if r["null_rmse"] <= NULL_LIMIT)
        best = min(stable, key=lambda r: (r["steps"], r["null_rmse"]))
        rows[method] = shift_scores(method, best["gain"], held_out)

    fastest = min(row["steps"] for name, row in rows.items() if name != "ashby")
    ashby = rows["ashby"]
    ratio = ashby["steps"] / fastest
    passed = ratio <= 0.5 and ashby["null_rmse"] <= NULL_LIMIT
    return {
        "scores": rows,
        "ratio": ratio,
        "verdict": "WIN" if passed else "OBSTRUCTION",
    }


if __name__ == "__main__":
    print(json.dumps({"depth": jerk(), "regime": regime()}, indent=2))
