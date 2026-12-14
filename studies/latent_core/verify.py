"""Independent, fail-closed CPU compilation and exact training replay check."""

import json
from pathlib import Path

import torch

from . import report
from .study import BURST, N
from .tasks import OOD_DEPTHS, SLOTS, sample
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
    results_path = Path(__file__).resolve().parent / "results.csv"
    committed = {(r["seed"], r["task"], r["depth"], r["burst"], r["arm"]): r
                 for r in report.load(results_path)}
    checks = {}
    ood_hits = 0
    ood_total = 0
    for seed in SEEDS:
        model = train("hybrid", seed)
        replay = train("hybrid", seed)
        state = replay.state_dict()
        for name, value in model.state_dict().items():
            if not torch.equal(value, state[name]):
                raise RuntimeError(f"Seed {seed} replay changed {name}")
        for suite in ("A", "A+", "B", "C", "C+"):
            task = suite[0]
            burst = BURST if "+" in suite else 0
            depth = SLOTS + 1 if task == "C" else 4
            rng = torch.Generator().manual_seed(seed + 9000)
            batch, _ = sample(task, depth, 8, rng, burst)
            with torch.no_grad():
                if not torch.equal(model(task, batch), replay(task, batch)):
                    raise RuntimeError(f"Seed {seed} replay changed {suite} logits")
                for ood_depth in OOD_DEPTHS:
                    offset = 10000 * seed + 100 * ord(task) + ood_depth
                    ood_batch, ood_trace = sample(
                        task, ood_depth, N, torch.Generator().manual_seed(offset), burst
                    )
                    hits = (model(task, ood_batch).argmax(-1) == ood_trace[:, -1]).sum().item()
                    expected_hits = committed[seed, task, ood_depth, burst, "hybrid"]["hits"]
                    if hits != expected_hits or hits != N:
                        raise RuntimeError(
                            f"Seed {seed} {suite} d={ood_depth} replay scored {hits}/{N} "
                            f"(committed {expected_hits})"
                        )
                    ood_hits += hits
                    ood_total += N
            if seed == SEEDS[0]:
                checks[suite] = check_graph(model, task, batch)
    return dict(torch=torch.__version__, backend="inductor", arm="hybrid",
                seeds=list(SEEDS), compile_seed=SEEDS[0], exact_replay=True,
                ood_hybrid_hits=ood_hits, ood_hybrid_total=ood_total, checks=checks)


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
