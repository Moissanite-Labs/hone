#!/usr/bin/env python3
"""Score measurements against the pre-registered H1-H14 gates.

Reads prereg/gates_h1_h14.json (a transcription of docs/PREREGISTRATION.md section 3) and a
measurements file, and reports for each hypothesis whether its registered kill gate is met,
clear or untested, and whether its registered promotion criterion is met, not met or
untested. Nothing here decides what counts as a pass: the thresholds are the sealed ones.

Rules
  kill gate   MET       at least one kill condition is true on the supplied numbers
              UNTESTED  none is true, and at least one could not be evaluated
              CLEAR     every kill condition was evaluated and none is true
  promotion   NOT_MET   at least one promotion condition is false
              UNTESTED  none is false, and at least one could not be evaluated
              MET       every promotion condition is true
  provisional the run has fewer seeds than the registered minimum for its scale
              (5 at Scale-1, 3 at Scale-2). A provisional run can show that a gate
              would be met; it cannot kill or promote.

Verdict (one per hypothesis)
  KILL_GATE_MET, PROMOTED, PROVISIONAL_PROMOTION_MET,
  NOT_KILLED_PROMOTION_NOT_MET, NOT_KILLED_PROMOTION_UNTESTED,
  NOT_TESTED_AS_REGISTERED (the kill gate could not be evaluated).
  PROMOTED is never given to a provisional run.

Standard library only.
    python3 tools/gate_check.py prereg/examples/pilot_2026-12-10.json
    python3 tools/gate_check.py results.json --format json
    python3 tools/gate_check.py --list-metrics
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GATES = REPO_ROOT / "prereg" / "gates_h1_h14.json"

_OPS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
}


def _target(cond: Dict[str, Any], scale: str = "scale1") -> Any:
    if "value_by_scale" in cond:
        by_scale = cond["value_by_scale"]
        if scale not in by_scale:
            raise ValueError(f"{cond['metric']}: no threshold registered for scale {scale!r}")
        return by_scale[scale]
    return cond["value"]


def _holds(cond: Dict[str, Any], metrics: Dict[str, Any], scale: str = "scale1"):
    """True/False if the condition can be evaluated, None if its metric is absent."""
    if cond["metric"] not in metrics or metrics[cond["metric"]] is None:
        return None
    got, want = metrics[cond["metric"]], _target(cond, scale)
    if isinstance(want, bool):
        if not isinstance(got, bool):
            raise ValueError(f"{cond['metric']}: expected a boolean, got {got!r}")
    else:
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            raise ValueError(f"{cond['metric']}: expected a number, got {got!r}")
        if not math.isfinite(got):
            raise ValueError(f"{cond['metric']}: expected a finite number, got {got!r}")
    return bool(_OPS[cond["op"]](got, want))


def _show(cond: Dict[str, Any], metrics: Dict[str, Any], scale: str = "scale1") -> str:
    want = _target(cond, scale)
    return f"{cond['metric']} = {metrics.get(cond['metric'])!r} (registered: {cond['op']} {want!r})"


def evaluate(gates: Dict[str, Any], measurements: Dict[str, Any]) -> Dict[str, Any]:
    scale = measurements.get("scale", "scale1")
    if scale not in gates["min_seeds"]:
        raise ValueError(f"unknown scale {scale!r}; expected one of {sorted(gates['min_seeds'])}")
    seeds = int(measurements.get("seeds", 0))
    min_seeds = int(gates["min_seeds"][scale])
    provisional = seeds < min_seeds
    supplied = measurements.get("hypotheses", {})
    unknown_h = sorted(set(supplied) - set(gates["gates"]))
    if unknown_h:
        raise ValueError(f"measurements name hypotheses with no registered gate: {unknown_h}")

    results: Dict[str, Any] = {}
    for hid, gate in gates["gates"].items():
        metrics = supplied.get(hid, {}).get("metrics", {})
        known = {c["metric"] for c in gate["kill"] + gate["promotion"]}
        unknown = sorted(set(metrics) - known)
        if unknown:
            raise ValueError(f"{hid}: metrics not in the registry: {unknown}")

        kill = [(c, _holds(c, metrics, scale=scale)) for c in gate["kill"]]
        promo = [(c, _holds(c, metrics, scale=scale)) for c in gate["promotion"]]
        kill_hits = [_show(c, metrics, scale=scale) for c, r in kill if r is True]
        kill_missing = [c["metric"] for c, r in kill if r is None]
        promo_fail = [_show(c, metrics, scale=scale) for c, r in promo if r is False]
        promo_missing = [c["metric"] for c, r in promo if r is None]

        kill_status = "MET" if kill_hits else ("UNTESTED" if kill_missing else "CLEAR")
        promo_status = "NOT_MET" if promo_fail else ("UNTESTED" if promo_missing else "MET")
        if kill_status == "MET":
            verdict = "KILL_GATE_MET"
        elif kill_status == "UNTESTED":
            verdict = "NOT_TESTED_AS_REGISTERED"
        elif promo_status == "MET":
            verdict = "PROVISIONAL_PROMOTION_MET" if provisional else "PROMOTED"
        elif promo_status == "UNTESTED":
            verdict = "NOT_KILLED_PROMOTION_UNTESTED"
        else:
            verdict = "NOT_KILLED_PROMOTION_NOT_MET"
        results[hid] = {
            "mechanism": gate["mechanism"],
            "verdict": verdict,
            "kill_gate": kill_status,
            "kill_conditions_met": kill_hits,
            "kill_metrics_missing": kill_missing,
            "promotion": promo_status,
            "promotion_conditions_failed": promo_fail,
            "promotion_metrics_missing": promo_missing,
            "notes": supplied.get(hid, {}).get("notes", ""),
        }
    return {
        "source": measurements.get("source", ""),
        "scale": scale,
        "seeds": seeds,
        "registered_min_seeds": min_seeds,
        "provisional": provisional,
        "results": results,
    }


def to_markdown(report: Dict[str, Any]) -> str:
    out: List[str] = []
    out.append(f"Source: {report['source'] or '(not given)'}")
    out.append(f"Scale: {report['scale']}; seeds: {report['seeds']} (registered minimum {report['registered_min_seeds']})")
    if report["provisional"]:
        out.append("PROVISIONAL: fewer seeds than registered. Gates shown as met would be met on these numbers; nothing is killed or promoted by this run.")
    out.append("")
    out.append("| H | Verdict | Kill gate | Promotion | Detail |")
    out.append("|---|---|---|---|---|")
    for hid, r in report["results"].items():
        detail: List[str] = []
        detail += [f"kill: {x}" for x in r["kill_conditions_met"]]
        detail += [f"promotion fails: {x}" for x in r["promotion_conditions_failed"]]
        if r["kill_gate"] == "UNTESTED":
            detail.append("kill metrics missing: " + ", ".join(r["kill_metrics_missing"]))
        out.append(f"| {hid} | {r['verdict']} | {r['kill_gate']} | {r['promotion']} | {'; '.join(detail).replace('|', '/')} |")
    notes = [(hid, r["notes"]) for hid, r in report["results"].items() if r["notes"]]
    if notes:
        out.append("")
        out.append("Notes supplied with the measurements:")
        out += [f"- {hid}: {text}" for hid, text in notes]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("measurements", type=Path, nargs="?")
    ap.add_argument("--list-metrics", action="store_true", help="print every registered metric name and exit")
    ap.add_argument("--gates", type=Path, default=DEFAULT_GATES)
    ap.add_argument("--format", choices=["md", "json"], default="md")
    args = ap.parse_args()
    gates = json.loads(args.gates.read_text(encoding="utf-8"))
    if args.list_metrics:
        for hid, gate in gates["gates"].items():
            print(f"{hid}  {gate['mechanism']}")
            for kind in ("kill", "promotion"):
                for c in gate[kind]:
                    val = c["value_by_scale"] if "value_by_scale" in c else c["value"]
                    print(f"    {kind:9s} {c['metric']} {c['op']} {val!r}  ({c['desc']})")
        return 0
    if args.measurements is None:
        ap.error("a measurements file is required unless --list-metrics is given")
    report = evaluate(gates, json.loads(args.measurements.read_text(encoding="utf-8")))
    print(json.dumps(report, indent=2) if args.format == "json" else to_markdown(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
