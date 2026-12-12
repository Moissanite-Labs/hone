"""Recompute pooled and per-seed gates from the CPU study's raw counts."""

import csv
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)
DEPTHS = (64, 256, 1024)
CONTROLS = ("CoT", "GRU", "Z256", "XOR", "CRC16", "FNV16-word")
UNTARGETED_CONTROLS = ("FNV16", "Slots-8")
TARGET = "GT-A8"


def load(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


def accuracy(rows, arm, tasks=("B+", "D+"), seeds=SEEDS, depths=DEPTHS, metric="hits"):
    subset = [r for r in rows if r["arm"] == arm and r["task"] in tasks
              and int(r["seed"]) in seeds and int(r["depth"]) in depths]
    cells = {(int(r["seed"]), int(r["depth"]), r["task"]) for r in subset}
    if len(cells) != len(subset) or len(cells) != len(tasks) * len(seeds) * len(depths):
        raise ValueError("missing or repeated result")
    return Fraction(sum(int(r[metric]) for r in subset), sum(int(r["n"]) for r in subset))


def neural_gate(rows):
    for seeds in (SEEDS, *((s,) for s in SEEDS)):
        target = accuracy(rows, TARGET, seeds=seeds)
        if any(target - accuracy(rows, arm, seeds=seeds) < Fraction(35, 100)
               for arm in CONTROLS):
            return False
        for task in ("B+", "D+"):
            if accuracy(rows, TARGET, (task,), seeds) < Fraction(95, 100):
                return False
    return all(accuracy(rows, TARGET, (task,), depths=(depth,)) >= Fraction(95, 100)
               for depth in DEPTHS for task in ("B+", "D+"))


def main():
    rows = load("neural.csv")
    print("arm          ID B+   ID D+  OOD B+  OOD D+  pooled   null    seed17  seed29  seed43")
    for arm in (*CONTROLS, *UNTARGETED_CONTROLS, TARGET):
        values = [accuracy(rows, arm, (task,), depths=depths)
                  for depths in (range(8, 33), DEPTHS) for task in ("B+", "D+")]
        values += [accuracy(rows, arm), accuracy(rows, arm, metric="null_hits")]
        values += [accuracy(rows, arm, seeds=(seed,)) for seed in SEEDS]
        print(f"{arm:10s}", " ".join(f"{float(x):7.2%}" for x in values))
    p95 = next(r["p95_ns"] for r in load("kernel.csv")
               if r["suite"] == "SPEED" and r["arm"] == TARGET)
    print(f"Recorded A8 p95 {p95} ns/byte")
    if Fraction(p95) >= 15 or not neural_gate(rows):
        raise SystemExit("Timing or neural accuracy gate missed")
    print("Recorded timing and neural accuracy gates passed")


if __name__ == "__main__":
    main()
