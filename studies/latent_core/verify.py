"""Independent, fail-closed CPU compilation and exact training replay check."""

import json

import torch

from .tasks import SLOTS, TASKS, sample
from .train import SEEDS, configure, train


@torch.no_grad()
def check_graph(model, replay, task: str, seed: int):
    depth = SLOTS + 1 if task == "C" else 4
    batch, _ = sample(task, depth, 8, torch.Generator().manual_seed(seed + 9000),
                      burst=64 if task == "A" else 0)
    expected = model(task, batch)
    if not torch.equal(expected, replay(task, batch)):
        raise RuntimeError("Seed replay changed the output")
    report = torch._dynamo.explain(model)(task, batch)
    if report.graph_count != 1 or report.graph_break_count != 0:
        raise RuntimeError(str(report.break_reasons))
    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    error = (compiled(task, batch) - expected).abs().max().item()
    if not error < 1e-5:
        raise RuntimeError(f"Excessive logit difference {error}")
    return dict(depth=depth, graphs=report.graph_count, breaks=report.graph_break_count,
                max_abs=error)


def verify():
    configure()
    seed = SEEDS[0]
    model = train("slots", seed)
    replay = train("slots", seed)
    for name, value in model.state_dict().items():
        if not torch.equal(value, replay.state_dict()[name]):
            raise RuntimeError(f"Seed replay changed {name}")
    checks = {task: check_graph(model, replay, task, seed) for task in TASKS}
    return dict(torch=torch.__version__, backend="inductor", seed=seed,
                exact_replay=True, checks=checks)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
