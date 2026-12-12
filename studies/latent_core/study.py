"""Run the paired CPU study and write individual seed measurements as CSV."""

import csv
from statistics import median
import sys
from time import perf_counter_ns

import torch

from .cost import flops, tokens
from .tasks import Batch, OOD_DEPTHS, SLOTS, TRAIN_DEPTHS, sample
from .train import ARMS, SEEDS, configure, train

N = 128
BURST = 64


def conditions():
    for task, burst in (("A", 0), ("A", BURST), ("B", 0), ("C", 0)):
        depths = range(1, SLOTS + 5) if task == "C" else TRAIN_DEPTHS
        for depth in (*depths, *OOD_DEPTHS):
            yield task, depth, burst


def latency(model, task: str, batch: Batch) -> int:
    """Median nanoseconds for one complete, warmed, greedy prediction."""
    single = Batch(*(x[:1] for x in batch))
    model(task, single).argmax(-1)
    times = []
    for _ in range(5):
        before = perf_counter_ns()
        model(task, single).argmax(-1)
        times.append(perf_counter_ns() - before)
    return median(times)


@torch.inference_mode()
def evaluate(seed, trained, shuffled, counts):
    for task, depth, burst in conditions():
        # Separate generators pair the clean and attacked A inputs exactly.
        offset = 10000 * seed + 100 * ord(task) + depth
        batch, trace = sample(task, depth, N, torch.Generator().manual_seed(offset), burst)
        target = trace[:, -1]
        hit = {k: model(task, batch).argmax(-1) == target for k, model in trained.items()}
        for arm, model in trained.items():
            null = shuffled[arm](task, batch).argmax(-1) == target
            yield dict(seed=seed, task=task, depth=depth, burst=burst, arm=arm, n=N,
                       hits=hit[arm].sum().item(), null_hits=null.sum().item(),
                       arm_only=(hit[arm] & ~hit["slots"]).sum().item(),
                       slots_only=(~hit[arm] & hit["slots"]).sum().item(),
                       params=counts[arm], flops=flops(arm, task, depth, burst),
                       tokens=tokens(arm, task, depth), ns=latency(model, task, batch))


def run():
    configure()
    for seed in SEEDS:
        trained = {k: train(k, seed) for k in ARMS}
        counts = {k: sum(p.numel() for p in m.parameters()) for k, m in trained.items()}
        if max(counts.values()) > 1.05 * min(counts.values()):
            raise RuntimeError(f"Parameter budget violated: {counts}")
        shuffled = {k: train(k, seed, shuffled=True) for k in ARMS}
        yield from evaluate(seed, trained, shuffled, counts)


if __name__ == "__main__":
    rows = run()
    first = next(rows)
    writer = csv.DictWriter(sys.stdout, fieldnames=first.keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerow(first)
    writer.writerows(rows)
