"""Recompute the gate comparisons from the counts, independent of PyTorch."""

import csv
from pathlib import Path
from statistics import median
import sys


def load(path):
    with Path(path).open(newline="") as stream:
        return [{k: v if k in ("task", "arm") else int(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]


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
    stack = [r for r in rows if r["task"] == "C" and r["arm"] == "cot"]
    previous = None
    for depth in sorted({r["depth"] for r in stack}):
        cell = [r for r in stack if r["depth"] == depth]
        wins = sum(r["arm_only"] for r in cell)
        losses = sum(r["slots_only"] for r in cell)
        if previous is not None and previous <= 0 and wins > losses:
            return depth, wins, losses
        previous = wins - losses
    return None


def report(rows):
    print("condition arm   ID      16      32      64    null-ID  null-OOD    OOD")
    passes = {}
    for name in ("A", "A+", "B", "C"):
        suite = [r for r in rows if r["task"] == name[0] and bool(r["burst"]) == ("+" in name)]
        for arm in ("cot", "direct", "gru", "slots"):
            group = [r for r in suite if r["arm"] == arm]
            short = [r for r in group if r["depth"] in (2, 4, 6, 8)]
            long = [r for r in group if r["depth"] in (16, 32, 64)]
            cells = [percent([r for r in long if r["depth"] == d]) for d in (16, 32, 64)]
            scores = [percent(short), *cells, percent(short, "null_hits"),
                      percent(long, "null_hits"), percent(long)]
            print(f"{name:2} {arm:6}", " ".join(f"{x:7.2f}" for x in scores))
        if name != "C":
            gains, costs, passes[name] = compare([r for r in suite if r["depth"] in (16, 32, 64)])
            print(name, "slot gains (pp) over CoT and GRU", *map(lambda x: round(x, 2), gains),
                  "CoT/slot time and words", *map(lambda x: round(x, 2), costs), passes[name])
    print("Joint pass", (passes["A"] or passes["A+"]) and passes["B"])
    print("First crossing (depth, CoT only, slots only)", crossover(rows))


if __name__ == "__main__":
    report(load(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("results.csv")))
