"""A tie, tampered receipt, or failed recall gate must fail closed."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from studies import persistent
from studies.verify import check_persistent, check_persistent_text, compare, index

RESULTS = Path(__file__).resolve().parents[1] / "studies" / "results"


def require(ok, message):
    """Explicit check: bare asserts disappear under python -O."""
    if not ok:
        raise AssertionError(message)


def test_duplicate_and_mismatched_rows():
    with pytest.raises(ValueError, match="duplicate"):
        index([{"seed": 17}] * 2, ["seed"], 2)
    a = {"targets": 128, "starts": "1" * 64, "test_bpb": 2.5}
    b = dict(a, fmt="small2", test_bpb=2.7, gptq_bpb=2.6)
    compare(a, b, 128, "test")
    for change in (
        {"targets": 127},
        {"starts": "2" * 64},
        {"test_bpb": float("nan")},
        {"gptq_bpb": a["test_bpb"]},
        {"test_bpb": 2.4},
    ):
        with pytest.raises(ValueError):
            compare(a, b | change, 128, "test")


def test_persistent_receipt_bounds_and_fail_closed():
    rows = [
        json.loads(line)
        for line in (RESULTS / "persistent.jsonl").read_text().splitlines()
    ]
    summary = check_persistent(rows)
    require(summary["total_4096"] == 11981, f"total_4096={summary['total_4096']}")
    require(summary["total_4096_n"] == 12000, f"total_4096_n={summary['total_4096_n']}")

    # Violate upper robust bound: robust ("all") > min(per-attack) for seed 61, length 128 (min is 994).
    bad_upper = copy.deepcopy(rows)
    all_row = next(
        r for r in bad_upper[1:-1] if r["seed"] == 61 and r["length"] == 128 and r["attack"] == "all"
    )
    all_row["correct"][3] = 995
    with pytest.raises(ValueError, match="robust bound"):
        check_persistent(bad_upper)

    # Violate lower Frechet / union bound: seed 61, length 128 attacks sum to 3988 -> lower bound 988.
    bad_lower = copy.deepcopy(rows)
    all_row = next(
        r for r in bad_lower[1:-1] if r["seed"] == 61 and r["length"] == 128 and r["attack"] == "all"
    )
    all_row["correct"][3] = 987
    with pytest.raises(ValueError, match="robust bound"):
        check_persistent(bad_lower)

    # Drop hx04 below 90% robust threshold -> fails even if footer claims OBSTRUCTION or WIN.
    bad_gate = copy.deepcopy(rows)
    for r in bad_gate[1:-1]:
        if r["seed"] == 17 and r["length"] == 128 and r["attack"] != "clean":
            r["correct"][3] = 899
    with pytest.raises(ValueError, match="recall_gate"):
        check_persistent(bad_gate)
    bad_gate[-1]["recall_gate"] = "OBSTRUCTION"
    with pytest.raises(ValueError, match="OBSTRUCTION"):
        check_persistent(bad_gate)

    # Drop per-attack margin below 10 percentage points.
    bad_margin = copy.deepcopy(rows)
    row_atk = next(
        r for r in bad_margin[1:-1] if r["seed"] == 17 and r["length"] == 128 and r["attack"] == "random"
    )
    row_atk["correct"][2] = 901
    with pytest.raises(ValueError, match="recall_gate"):
        check_persistent(bad_margin)


def test_persistent_text_receipt_fail_closed():
    rows = [
        json.loads(line)
        for line in (RESULTS / "persistent-text.jsonl").read_text().splitlines()
    ]
    deltas = check_persistent_text(rows)
    require(len(deltas) == 3, f"deltas={deltas}")

    bad_delta = copy.deepcopy(rows)
    bad_delta[0]["delta"] += 1e-6
    with pytest.raises(ValueError, match="delta"):
        check_persistent_text(bad_delta)

    bad_targets = copy.deepcopy(rows)
    bad_targets[0]["targets"] = 60287
    with pytest.raises(ValueError, match="targets"):
        check_persistent_text(bad_targets)

    bad_nan = copy.deepcopy(rows)
    bad_nan[0]["hx04"] = float("nan")
    with pytest.raises(ValueError, match="values"):
        check_persistent_text(bad_nan)


def test_persistent_cli_exit_status_for_win_and_obstruction(monkeypatch, capsys):
    def fake_pass(seed, steps=800, groups=250, lengths=(6, 128, 4096)):
        yield {"seed": seed, "length": 128, "attack": "random", "n": 100, "correct": [25, 25, 80, 90], "shuffled": [25] * 4}
        yield {"seed": seed, "length": 128, "attack": "all", "n": 100, "correct": [10, 10, 50, 90]}

    monkeypatch.setattr(persistent, "run", fake_pass)
    rc = persistent.main(["--seeds", "17"])
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    require(rc == 0, f"rc={rc}")
    require(out[-1] == {"recall_gate": "WIN"}, f"footer={out[-1]}")

    def fake_fail_robust(seed, steps=800, groups=250, lengths=(6, 128, 4096)):
        yield {"seed": seed, "length": 128, "attack": "random", "n": 100, "correct": [25, 25, 25, 95], "shuffled": [25] * 4}
        yield {"seed": seed, "length": 128, "attack": "all", "n": 100, "correct": [10, 10, 10, 89]}

    monkeypatch.setattr(persistent, "run", fake_fail_robust)
    rc = persistent.main(["--seeds", "17"])
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    require(rc != 0, f"rc={rc}")
    require(out[-1] == {"recall_gate": "OBSTRUCTION"}, f"footer={out[-1]}")

    def fake_fail_margin(seed, steps=800, groups=250, lengths=(6, 128, 4096)):
        yield {"seed": seed, "length": 128, "attack": "random", "n": 100, "correct": [25, 25, 86, 95], "shuffled": [25] * 4}
        yield {"seed": seed, "length": 128, "attack": "all", "n": 100, "correct": [10, 10, 50, 95]}

    monkeypatch.setattr(persistent, "run", fake_fail_margin)
    rc = persistent.main(["--seeds", "17"])
    out = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    require(rc != 0, f"rc={rc}")
    require(out[-1] == {"recall_gate": "OBSTRUCTION"}, f"footer={out[-1]}")


def test_persistent_subprocess_emits_obstruction_and_exits_nonzero():
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "studies.persistent",
            "--seeds",
            "17",
            "--steps",
            "1",
            "--groups",
            "4",
            "--lengths",
            "6",
            "128",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    require(proc.returncode != 0, f"returncode={proc.returncode}")
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    require(lines[0] == {"arms": ["hx03", "fifo", "ema", "hx04"], "parameters": 21360}, f"header={lines[0]}")
    require(lines[-1] == {"recall_gate": "OBSTRUCTION"}, f"footer={lines[-1]}")
