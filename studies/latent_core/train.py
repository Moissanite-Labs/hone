"""Matched training streams and independent whole-trajectory permutations."""

import torch

from .latent import Hybrid, Persistent, Recurrent
from .tasks import TASKS, TRAIN_DEPTHS, sample
from .transformer import Transformer

ARMS = {"cot": lambda: Transformer(True), "direct": lambda: Transformer(False),
        "gru": Recurrent, "slots": Persistent, "hybrid": Hybrid}
SEEDS = (17, 29, 43)
BATCH = 32
CYCLES = 30


def configure():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def train(arm: str, seed: int, shuffled: bool = False, cycles: int = CYCLES):
    torch.random.default_generator.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 1000)
    null = torch.Generator().manual_seed(seed + 2000)
    model = ARMS[arm]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, foreach=False)
    for _ in range(cycles):
        for depth in TRAIN_DEPTHS:
            for task in TASKS:
                batch, trace = sample(task, depth, BATCH, rng)
                copies = batch.values
                if shuffled:
                    order = torch.randperm(BATCH, generator=null)
                    trace, copies = trace[order], copies[order]
                optimizer.zero_grad(set_to_none=True)
                loss = model.loss(task, batch, trace, copies)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
    return model.eval()
