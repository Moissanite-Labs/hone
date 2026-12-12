"""Independent, fail-closed CPU compilation and exact training replay check."""

import json

import torch

from .study import BURST
from .tasks import SLOTS, sample
from .train import SEEDS, configure, train


@torch.no_grad()
def check_graph(model, task, batch):
    expected = model(task, batch)
    report = torch._dynamo.explain(model)(task, batch)
    if report.graph_count != 1 or report.graph_break_count != 0:
        raise RuntimeError(str(report.break_reasons))
    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=False)
    error = (compiled(task, batch) - expected).abs().max().item()
    if not error < 1e-5:
        raise RuntimeError(f"Excessive logit difference {error}")
    return dict(depth=batch.ops.size(1), records=batch.keys.size(1),
                graphs=report.graph_count, breaks=report.graph_break_count, max_abs=error)


def verify():
    configure()
    checks = {}
    for seed in SEEDS:
        model = train("hybrid", seed)
        replay = train("hybrid", seed)
        state = replay.state_dict()
        for name, value in model.state_dict().items():
            if not torch.equal(value, state[name]):
                raise RuntimeError(f"Seed {seed} replay changed {name}")
        for suite in ("A", "A+", "B", "C", "C+"):
            task = suite[0]
            depth = SLOTS + 1 if task == "C" else 4
            rng = torch.Generator().manual_seed(seed + 9000)
            batch, _ = sample(task, depth, 8, rng, BURST if "+" in suite else 0)
            with torch.no_grad():
                if not torch.equal(model(task, batch), replay(task, batch)):
                    raise RuntimeError(f"Seed {seed} replay changed {suite} logits")
            if seed == SEEDS[0]:
                checks[suite] = check_graph(model, task, batch)
    return dict(torch=torch.__version__, backend="inductor", arm="hybrid",
                seeds=SEEDS, compile_seed=SEEDS[0], exact_replay=True, checks=checks)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
