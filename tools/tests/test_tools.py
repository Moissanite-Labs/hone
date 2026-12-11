"""Tests for tools/verify_seal.py and tools/gate_check.py. Standard library only.

    python3 -m unittest discover -s tools/tests -v
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import gate_check  # noqa: E402
import verify_seal  # noqa: E402

GATES = json.loads((ROOT / "prereg" / "gates_h1_h14.json").read_text(encoding="utf-8"))
PREREG = (ROOT / "docs" / "PREREGISTRATION.md").read_bytes()


class SealTests(unittest.TestCase):
    def test_repository_seals_hold(self):
        lines, errors = verify_seal.verify(ROOT, ROOT / "docs" / "SEALS.json")
        self.assertEqual(errors, [])
        self.assertGreaterEqual(len([ln for ln in lines if ln.startswith("ok")]), 2)

    def _copy(self, tmp: Path) -> Path:
        (tmp / "docs").mkdir()
        shutil.copy(ROOT / "docs" / "SEALS.json", tmp / "docs" / "SEALS.json")
        shutil.copy(ROOT / "docs" / "PREREGISTRATION.md", tmp / "docs" / "PREREGISTRATION.md")
        return tmp / "docs" / "PREREGISTRATION.md"

    def test_one_changed_byte_inside_a_seal_fails(self):
        with tempfile.TemporaryDirectory() as d:
            doc = self._copy(Path(d))
            data = bytearray(doc.read_bytes())
            data[1000] ^= 0x01
            doc.write_bytes(bytes(data))
            _, errors = verify_seal.verify(Path(d), Path(d) / "docs" / "SEALS.json")
            self.assertTrue(any("BROKEN" in e for e in errors), errors)

    def test_appending_is_allowed_but_reported_and_strict_rejects_it(self):
        with tempfile.TemporaryDirectory() as d:
            doc = self._copy(Path(d))
            doc.write_bytes(doc.read_bytes() + b"\n## Addendum Z\nnew text\n")
            lines, errors = verify_seal.verify(Path(d), Path(d) / "docs" / "SEALS.json")
            self.assertEqual(errors, [])
            self.assertTrue(any(ln.startswith("tail") for ln in lines))
            _, strict_errors = verify_seal.verify(Path(d), Path(d) / "docs" / "SEALS.json", strict=True)
            self.assertTrue(strict_errors)

    def test_truncating_below_a_seal_fails(self):
        with tempfile.TemporaryDirectory() as d:
            doc = self._copy(Path(d))
            doc.write_bytes(doc.read_bytes()[:40000])
            _, errors = verify_seal.verify(Path(d), Path(d) / "docs" / "SEALS.json")
            self.assertTrue(any("covers" in e for e in errors), errors)


class GateRegistryTests(unittest.TestCase):
    def test_registry_points_at_the_base_seal(self):
        src = GATES["source"]
        ledger = json.loads((ROOT / "docs" / "SEALS.json").read_text(encoding="utf-8"))
        base = ledger["files"][src["file"]][0]
        self.assertEqual((src["sealed_bytes"], src["sealed_sha256"]), (base["bytes"], base["sha256"]))

    def test_all_fourteen_gates_present_and_well_formed(self):
        self.assertEqual(list(GATES["gates"]), [f"H{i}" for i in range(1, 15)])
        for hid, gate in GATES["gates"].items():
            self.assertTrue(gate["kill"] and gate["promotion"], hid)
            for cond in gate["kill"] + gate["promotion"]:
                self.assertIn(cond["op"], ("<", "<=", ">", ">=", "=="), hid)
                self.assertIsInstance(cond["value"], (bool, int, float), hid)
                self.assertTrue(cond["metric"] and cond["desc"], hid)

    def test_quoted_text_is_byte_identical_to_the_sealed_row(self):
        sealed = PREREG[: GATES["source"]["sealed_bytes"]].decode("utf-8")
        rows = {ln.split("**")[1]: ln for ln in sealed.split("\n") if ln.startswith("| **H")}
        for hid, gate in GATES["gates"].items():
            for field in ("mechanism", "nulls_text", "kill_text", "promotion_text"):
                self.assertIn(gate[field], rows[hid], f"{hid}.{field} is not verbatim from the sealed table row")

    def test_holm_condition_present_exactly_where_the_text_asks_for_it(self):
        for hid, gate in GATES["gates"].items():
            in_text = "p_{\\mathrm{Holm}}" in gate["promotion_text"]
            in_conditions = any(c["metric"] == "p_holm" for c in gate["promotion"])
            self.assertEqual(in_text, in_conditions, hid)

    def test_no_value_satisfies_both_a_kill_condition_and_promotion_on_the_same_metric(self):
        # A number that triggers a kill condition must not also pass the promotion
        # threshold registered for the same metric.
        for hid, gate in GATES["gates"].items():
            promo = {c["metric"]: c for c in gate["promotion"]}
            for k in gate["kill"]:
                p = promo.get(k["metric"])
                if p is None or isinstance(k["value"], bool):
                    continue
                for probe in (k["value"] - 1e-9, k["value"] + 1e-9, p["value"]):
                    kill_true = gate_check._holds(k, {k["metric"]: probe})
                    promo_true = gate_check._holds(p, {p["metric"]: probe})
                    self.assertFalse(kill_true and promo_true, f"{hid} {k['metric']} at {probe}")


def _run(hyp, seeds=5, scale="scale1"):
    return gate_check.evaluate(GATES, {"scale": scale, "seeds": seeds, "hypotheses": hyp})


H3_PASSING = {"nonmonotone_residual_token_pct": 1.0, "mean_flop_saving_pct_vs_fixed_depth_null": 22.0,
              "accuracy_delta_pp_vs_fixed_depth_null": 0.1, "halting_depth_difficulty_corr_r": 0.6}


class GateEvaluationTests(unittest.TestCase):
    def test_nothing_supplied_means_not_tested(self):
        rep = _run({})
        self.assertEqual({r["verdict"] for r in rep["results"].values()}, {"NOT_TESTED_AS_REGISTERED"})

    def test_one_true_kill_condition_is_enough(self):
        r = _run({"H7": {"metrics": {"retained_base_accuracy_pct": 80.2}}})["results"]["H7"]
        self.assertEqual((r["verdict"], r["kill_gate"]), ("KILL_GATE_MET", "MET"))

    def test_a_clear_kill_condition_does_not_clear_the_gate_while_others_are_missing(self):
        r = _run({"H7": {"metrics": {"retained_base_accuracy_pct": 99.0}}})["results"]["H7"]
        self.assertEqual((r["verdict"], r["kill_gate"]), ("NOT_TESTED_AS_REGISTERED", "UNTESTED"))

    def test_promoted_needs_every_condition_and_the_registered_seed_count(self):
        self.assertEqual(_run({"H3": {"metrics": H3_PASSING}})["results"]["H3"]["verdict"], "PROMOTED")
        one_seed = _run({"H3": {"metrics": H3_PASSING}}, seeds=1)
        self.assertTrue(one_seed["provisional"])
        self.assertNotEqual(one_seed["results"]["H3"]["verdict"], "PROMOTED")
        self.assertEqual(_run({"H3": {"metrics": H3_PASSING}}, seeds=3, scale="scale2")["results"]["H3"]["verdict"], "PROMOTED")

    def test_between_kill_and_promotion_thresholds(self):
        m = dict(H3_PASSING, mean_flop_saving_pct_vs_fixed_depth_null=17.0)
        r = _run({"H3": {"metrics": m}})["results"]["H3"]
        self.assertEqual((r["verdict"], r["kill_gate"], r["promotion"]), ("NOT_KILLED_PROMOTION_NOT_MET", "CLEAR", "NOT_MET"))

    def test_kill_clear_with_promotion_metric_missing(self):
        m = {k: v for k, v in H3_PASSING.items() if k != "halting_depth_difficulty_corr_r"}
        r = _run({"H3": {"metrics": m}})["results"]["H3"]
        self.assertEqual(r["verdict"], "NOT_KILLED_PROMOTION_UNTESTED")

    def test_boolean_conditions(self):
        m = {"retained_base_accuracy_pct": 99.0, "beats_a0_null_on_pareto": True, "beats_random_orthogonal_null_on_pareto": False}
        self.assertEqual(_run({"H7": {"metrics": m}})["results"]["H7"]["verdict"], "KILL_GATE_MET")

    def test_unknown_names_and_wrong_types_are_errors(self):
        with self.assertRaises(ValueError):
            _run({"H99": {"metrics": {}}})
        with self.assertRaises(ValueError):
            _run({"H3": {"metrics": {"flop_saving": 30}}})
        with self.assertRaises(ValueError):
            _run({"H7": {"metrics": {"beats_a0_null_on_pareto": 1}}})

    def test_example_pilot_file(self):
        pilot = json.loads((ROOT / "prereg" / "examples" / "pilot_2026-12-10.json").read_text(encoding="utf-8"))
        rep = gate_check.evaluate(GATES, pilot)
        self.assertTrue(rep["provisional"])
        met = sorted(h for h, r in rep["results"].items() if r["verdict"] == "KILL_GATE_MET")
        self.assertEqual(met, ["H11", "H3", "H5", "H7"])
        self.assertEqual(rep["results"]["H2"]["promotion"], "NOT_MET")
        self.assertNotIn("PROMOTED", {r["verdict"] for r in rep["results"].values()})
        self.assertIn("| H7 | KILL_GATE_MET |", gate_check.to_markdown(rep))


if __name__ == "__main__":
    unittest.main()
