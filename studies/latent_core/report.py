"""Recompute the gate comparisons from the counts, independent of PyTorch."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import median

SUITES = ("A", "A+", "B", "C", "C+")
ARMS = ("cot", "direct", "gru", "slots", "hybrid")
ID = (2, 4, 6, 8)
OOD = (16, 32, 64)
SPEEDUPS = {"A": 4, "A+": 4, "B": 3}


def load(path):
    with Path(path).open(newline="") as stream:
        return [{k: v if k in ("task", "arm") else int(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]


def suite(rows, name):
    burst = 64 if name.endswith("+") else 0
    return [r for r in rows if r["task"] == name[0] and r["burst"] == burst]


def percent(rows, column="hits"):
    return 100 * sum(r[column] for r in rows) / sum(r["n"] for r in rows)


def compare(rows):
    groups = {k: [r for r in rows if r["arm"] == k] for k in ("cot", "gru", "slots")}
    slots, cot = groups["slots"], groups["cot"]
    gains = [percent(slots) - percent(groups[k]) for k in ("cot", "gru")]
    costs = [median(r[k] for r in cot) / median(r[k] for r in slots)
             for k in ("ns", "tokens")]
    return gains, costs, min(gains) >= 10 and max(costs) >= 2


def crossover(rows):
    stack = [r for r in suite(rows, "C") if r["arm"] == "cot" and r["depth"] <= max(OOD)]
    previous = None
    for depth in sorted({r["depth"] for r in stack}):
        cell = [r for r in stack if r["depth"] == depth]
        wins = sum(r["arm_only"] for r in cell)
        losses = sum(r["slots_only"] for r in cell)
        if previous is not None and previous <= 0 and wins > losses:
            return depth, wins, losses
        previous = wins - losses
    return None


def speedup(rows):
    def time(arm):
        return median(r["ns"] for r in rows if r["arm"] == arm)
    return time("cot") / time("hybrid")


def gate_checks(rows):
    """Yield the measurement and inclusive floor for each hybrid criterion."""
    expected = sorted(product((17, 29, 43), OOD))
    for name in SUITES:
        long = [r for r in suite(rows, name) if r["depth"] in OOD]
        scores = {}
        for arm in ARMS:
            cells = [r for r in long if r["arm"] == arm]
            if sorted((r["seed"], r["depth"]) for r in cells) != expected:
                raise ValueError(f"Missing or duplicated OOD cell for {name} {arm}")
            scores[arm] = percent(cells)
        yield f"{name} OOD %", scores["hybrid"], 95
        if name in ("A+", "C+"):
            yield f"{name} over CoT (pp)", scores["hybrid"] - scores["cot"], 50
        if name in ("C", "C+"):
            yield f"{name} over slots (pp)", scores["hybrid"] - scores["slots"], 50
        if name in SPEEDUPS:
            at64 = [r for r in long if r["depth"] == 64]
            yield f"{name} speedup at 64", speedup(at64), SPEEDUPS[name]


def unified_gate(rows):
    return all(value >= floor for _, value, floor in gate_checks(rows))


def matrix(rows):
    print("Task Arm    Params      ID       2       4       6       8       9"
          "      16      32      64     OOD Null-ID Null-OOD"
          "  FLOPs@64      µs@64  Spills/Restores@64")
    for name in SUITES:
        group = suite(rows, name)
        for arm in ARMS:
            cells = [r for r in group if r["arm"] == arm]
            short = [r for r in cells if r["depth"] in ID]
            long = [r for r in cells if r["depth"] in OOD]
            by_depth = [percent([r for r in cells if r["depth"] == d]) for d in (*ID, 9, *OOD)]
            scores = [percent(short), *by_depth, percent(long),
                      percent(short, "null_hits"), percent(long, "null_hits")]
            at64 = [r for r in long if r["depth"] == 64]
            cost = at64[0]
            us = median(r["ns"] for r in at64) / 1000
            print(f"{name:4} {arm:6} {cost['params']:6}", " ".join(f"{x:7.2f}" for x in scores),
                  f"{cost['flops']:10} {us:10.3f}  {cost['spills']}/{cost['restores']}")


def report(rows, per_seed=False):
    matrix(rows)
    if per_seed:
        for seed in sorted({r["seed"] for r in rows}):
            print(f"\nSeed {seed}")
            matrix([r for r in rows if r["seed"] == seed])

    print("\nHybrid gate")
    for label, value, floor in gate_checks(rows):
        print(f"{label:20} {value:7.2f}  minimum {floor:2}  {'pass' if value >= floor else 'miss'}")
    print("Unified pass", unified_gate(rows))
    attacked = [r for r in suite(rows, "C+") if r["arm"] == "cot" and r["depth"] in OOD]
    print(f"CoT with benign repeats {percent(attacked, 'benign_hits'):.2f}%  "
          f"with conflicts {percent(attacked):.2f}%")
    for name in ("C", "C+"):
        hybrid = [r for r in suite(rows, name) if r["arm"] == "hybrid"]
        sweep = [r for r in hybrid if 9 <= r["depth"] <= 64]
        print(f"{name} hybrid at 9–64  {sum(r['hits'] for r in sweep)}/{sum(r['n'] for r in sweep)}")
        stress = [r for r in hybrid if r["depth"] == 128]
        if stress:
            us = median(r["ns"] for r in stress) / 1000
            print(f"{name} hybrid at 128  {percent(stress):.2f}%  {us:.3f} µs  "
                  f"{stress[0]['spills']} spills  {stress[0]['restores']} restores")

    print("\nPooled over depths 16, 32 and 64")
    passes = {}
    for name in SPEEDUPS:
        long = [r for r in suite(rows, name) if r["depth"] in OOD]
        gains, costs, passes[name] = compare(long)
        print(f"{name:2} CoT/hybrid time {speedup(long):.2f}×  "
              f"slot gains over CoT and GRU {gains[0]:+.2f}, {gains[1]:+.2f} pp  "
              f"CoT/slot time {costs[0]:.2f}×  words {costs[1]:.2f}×  "
              f"original gate {'pass' if passes[name] else 'miss'}")
    print("Original joint pass", (passes["A"] or passes["A+"]) and passes["B"])
    print("First clean C crossing (depth, CoT only, slots only)", crossover(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path,
                        default=Path(__file__).with_name("results.csv"))
    parser.add_argument("--per-seed", action="store_true", help="Also print each seed's matrix")
    args = parser.parse_args()
    report(load(args.csv), args.per_seed)
