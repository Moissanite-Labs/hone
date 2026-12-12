"""Post hoc diagnostic for short-stack accuracy after shuffled training."""

import csv
import sys

import torch

from .study import N
from .tasks import OOD_DEPTHS, TRAIN_DEPTHS, sample
from .train import SEEDS, configure, train


def diagnose():
    configure()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("seed", "depth", "null_hits", "predicted_start", "start_hits",
                     "permuted_hits"))
    for seed in SEEDS:
        model = train("cot", seed, shuffled=True)
        with torch.inference_mode():
            for depth in (*TRAIN_DEPTHS, *OOD_DEPTHS):
                offset = 10000 * seed + 100 * ord("C") + depth
                batch, trace = sample("C", depth, N, torch.Generator().manual_seed(offset))
                predicted = model("C", batch).argmax(-1)
                target = trace[:, -1]
                order = torch.randperm(N, generator=torch.Generator().manual_seed(offset + 5000))
                writer.writerow((seed, depth, (predicted == target).sum().item(),
                                 (predicted == batch.start).sum().item(),
                                 (batch.start == target).sum().item(),
                                 (predicted == target[order]).sum().item()))


if __name__ == "__main__":
    diagnose()
