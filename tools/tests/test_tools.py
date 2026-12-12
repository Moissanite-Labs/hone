"""Tests for tools/verify_seal.py and tools/gate_check.py. Standard library only.

    python3 -m unittest discover -s tools/tests -v
"""
import hashlib
import json
import shutil
import subprocess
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

    def _git(self, repo: Path, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    def _init_git_repo(self, repo: Path) -> None:
        self._git(repo, "init")
        self._git(repo, "config", "user.email", "test@example.com")
        self._git(repo, "config", "user.name", "Test")

    def _make_seal(self, label: str, data: bytes, sealed_in: str) -> dict:
        return {
            "label": label,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "sealed_in": sealed_in,
        }

    def test_repository_initial_ledger_anchors_to_base_history(self):
        # Resolve the base commit before the ledger was introduced (the parent of the
        # first commit that added docs/SEALS.json, or origin/main when available).
        proc = subprocess.run(
            ["git", "-C", str(ROOT), "rev-list", "--reverse", "HEAD", "--", "docs/SEALS.json"],
            capture_output=True,
            text=True,
            check=True,
        )
        first_ledger_commit = proc.stdout.splitlines()[0].strip()
        base_ref = self._git(ROOT, "rev-parse", f"{first_ledger_commit}^")
        lines, errors = verify_seal.verify(
            ROOT, ROOT / "docs" / "SEALS.json", strict=True, base_ref=base_ref
        )
        self.assertEqual(errors, [])
        self.assertTrue(any("6de7e6f" in ln for ln in lines), lines)
        self.assertTrue(any("5309587" in ln for ln in lines), lines)

    def test_base_ref_rejects_simultaneous_text_and_ledger_rewrite_in_subsequent_pr(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            self._init_git_repo(repo)
            (repo / "docs").mkdir()
            v1 = b"section 1 original\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v1)
            self._git(repo, "add", "docs/PREREGISTRATION.md")
            self._git(repo, "commit", "-m", "v1")
            c1 = self._git(repo, "rev-parse", "--short=7", "HEAD")

            ledger = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Base", v1, f"commit {c1}"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
            self._git(repo, "add", "docs/SEALS.json")
            self._git(repo, "commit", "-m", "add ledger")
            trusted_base = self._git(repo, "rev-parse", "HEAD")

            # Tamper with sealed text AND rewrite the ledger digest together.
            v1_tampered = b"section 1 TAMPERED\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v1_tampered)
            tampered_ledger = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Base", v1_tampered, "rewritten"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(
                json.dumps(tampered_ledger, indent=2), encoding="utf-8"
            )
            # Without --base-ref the self-consistent tamper passes; with --base-ref it fails.
            _, self_errors = verify_seal.verify(repo, repo / "docs" / "SEALS.json", strict=True)
            self.assertEqual(self_errors, [])
            _, base_errors = verify_seal.verify(
                repo, repo / "docs" / "SEALS.json", strict=True, base_ref=trusted_base
            )
            self.assertTrue(any("BROKEN" in e for e in base_errors), base_errors)
            self.assertTrue(any("append-only" in e for e in base_errors), base_errors)

            # Restoring sealed prefix and appending Addendum B + a new ledger entry passes.
            v2 = v1 + b"addendum B\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v2)
            appended_ledger = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Base", v1, f"commit {c1}"),
                        self._make_seal("Addendum B", v2, "the commit that adds Addendum B"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(
                json.dumps(appended_ledger, indent=2), encoding="utf-8"
            )
            _, ok_errors = verify_seal.verify(
                repo, repo / "docs" / "SEALS.json", strict=True, base_ref=trusted_base
            )
            self.assertEqual(ok_errors, [])

    def test_initial_ledger_rejects_rewritten_historical_text_or_dropped_anchor(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            self._init_git_repo(repo)
            (repo / "docs").mkdir()
            v1 = b"base preregistration text\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v1)
            self._git(repo, "add", "docs/PREREGISTRATION.md")
            self._git(repo, "commit", "-m", "base")
            c1 = self._git(repo, "rev-parse", "--short=7", "HEAD")

            v2 = v1 + b"addendum A text\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v2)
            self._git(repo, "add", "docs/PREREGISTRATION.md")
            self._git(repo, "commit", "-m", "addendum A")
            c2 = self._git(repo, "rev-parse", "--short=7", "HEAD")
            trusted_base = self._git(repo, "rev-parse", "HEAD")

            # Tamper with v1 bytes while introducing the first ledger with matching forged digests.
            v2_tampered = b"BASE preregistration text\naddendum A text\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v2_tampered)
            forged_ledger = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Base", v2_tampered[: len(v1)], f"commit {c1}"),
                        self._make_seal("Addendum A", v2_tampered, f"commit {c2}"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(
                json.dumps(forged_ledger, indent=2), encoding="utf-8"
            )
            _, tamper_errors = verify_seal.verify(
                repo, repo / "docs" / "SEALS.json", strict=True, base_ref=trusted_base
            )
            self.assertTrue(any("historical version" in e for e in tamper_errors), tamper_errors)

            # Even with intact bytes, omitting the earlier historical version c1 from the initial ledger fails.
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v2)
            missing_anchor = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Addendum A", v2, f"commit {c2}"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(
                json.dumps(missing_anchor, indent=2), encoding="utf-8"
            )
            _, missing_errors = verify_seal.verify(
                repo, repo / "docs" / "SEALS.json", strict=True, base_ref=trusted_base
            )
            self.assertTrue(any("missing anchor seal" in e for e in missing_errors), missing_errors)

            # Anchoring both historical commits + appending Addendum B passes cleanly.
            v3 = v2 + b"addendum B text\n"
            (repo / "docs" / "PREREGISTRATION.md").write_bytes(v3)
            good_ledger = {
                "schema": "hone-seals-v1",
                "files": {
                    "docs/PREREGISTRATION.md": [
                        self._make_seal("Base", v1, f"commit {c1}"),
                        self._make_seal("Addendum A", v2, f"commit {c2}"),
                        self._make_seal("Addendum B", v3, "the commit that adds Addendum B"),
                    ]
                },
            }
            (repo / "docs" / "SEALS.json").write_text(
                json.dumps(good_ledger, indent=2), encoding="utf-8"
            )
            _, ok_errors = verify_seal.verify(
                repo, repo / "docs" / "SEALS.json", strict=True, base_ref=trusted_base
            )
            self.assertEqual(ok_errors, [])


class GateRegistryTests(unittest.TestCase):
    def test_registry_points_at_the_base_seal(self):
        src = GATES["source"]
        ledger = json.loads((ROOT / "docs" / "SEALS.json").read_text(encoding="utf-8"))
        base = ledger["files"][src["file"]][0]
        self.assertEqual((src["sealed_bytes"], src["sealed_sha256"]), (base["bytes"], base["sha256"]))

    def test_all_fourteen_gates_present_and_well_formed(self):
        self.assertEqual(list(GATES["gates"]), [f"H{i}" for i in range(1, 15)])
        scales = set(GATES["min_seeds"])
        for hid, gate in GATES["gates"].items():
            self.assertTrue(gate["kill"] and gate["promotion"], hid)
            for cond in gate["kill"] + gate["promotion"]:
                self.assertIn(cond["op"], ("<", "<=", ">", ">=", "=="), hid)
                has_val = "value" in cond
                has_scale = "value_by_scale" in cond
                self.assertNotEqual(has_val, has_scale, hid)
                if has_val:
                    self.assertIsInstance(cond["value"], (bool, int, float), hid)
                else:
                    self.assertEqual(set(cond["value_by_scale"]), scales, hid)
                    for v in cond["value_by_scale"].values():
                        self.assertIsInstance(v, (bool, int, float), hid)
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
        for scale in GATES["min_seeds"]:
            for hid, gate in GATES["gates"].items():
                promo = {c["metric"]: c for c in gate["promotion"]}
                for k in gate["kill"]:
                    p = promo.get(k["metric"])
                    kv = gate_check._target(k, scale)
                    if p is None or isinstance(kv, bool):
                        continue
                    pv = gate_check._target(p, scale)
                    for probe in (kv - 1e-9, kv + 1e-9, pv):
                        kill_true = gate_check._holds(k, {k["metric"]: probe}, scale=scale)
                        promo_true = gate_check._holds(p, {p["metric"]: probe}, scale=scale)
                        self.assertFalse(kill_true and promo_true, f"{hid} {scale} {k['metric']} at {probe}")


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

    def test_h11_traffic_threshold_depends_on_scale(self):
        h11_8x = {
            "val_ppl_loss_pct_vs_iso_flop_dense_core": 1.0,
            "val_ppl_loss_pct_vs_full_dense_core": 1.0,
            "beats_iso_param_lowrank_or_pruned_null": True,
            "rel_ppl_gain_pct_vs_lowrank_null": 6.0,
            "weight_traffic_reduction_x": 8.0,
        }
        r_s1 = _run({"H11": {"metrics": h11_8x}}, seeds=5, scale="scale1")["results"]["H11"]
        self.assertEqual((r_s1["verdict"], r_s1["kill_gate"], r_s1["promotion"]), ("PROMOTED", "CLEAR", "MET"))

        r_s2 = _run({"H11": {"metrics": h11_8x}}, seeds=3, scale="scale2")["results"]["H11"]
        self.assertEqual(
            (r_s2["verdict"], r_s2["kill_gate"], r_s2["promotion"]),
            ("NOT_KILLED_PROMOTION_NOT_MET", "CLEAR", "NOT_MET"),
        )
        self.assertTrue(any("16.0" in msg for msg in r_s2["promotion_conditions_failed"]), r_s2)

        h11_16x = dict(h11_8x, weight_traffic_reduction_x=16.0)
        r_s2_pass = _run({"H11": {"metrics": h11_16x}}, seeds=3, scale="scale2")["results"]["H11"]
        self.assertEqual((r_s2_pass["verdict"], r_s2_pass["promotion"]), ("PROMOTED", "MET"))

    def test_h11_separates_iso_flop_kill_and_full_dense_promotion_controls(self):
        iso_only = {
            "val_ppl_loss_pct_vs_iso_flop_dense_core": 1.0,
            "beats_iso_param_lowrank_or_pruned_null": True,
            "rel_ppl_gain_pct_vs_lowrank_null": 6.0,
            "weight_traffic_reduction_x": 8.0,
        }
        r_iso = _run({"H11": {"metrics": iso_only}}, seeds=5, scale="scale1")["results"]["H11"]
        self.assertEqual(
            (r_iso["verdict"], r_iso["kill_gate"], r_iso["promotion"]),
            ("NOT_KILLED_PROMOTION_UNTESTED", "CLEAR", "UNTESTED"),
        )
        self.assertEqual(r_iso["promotion_metrics_missing"], ["val_ppl_loss_pct_vs_full_dense_core"])

        full_only = {
            "val_ppl_loss_pct_vs_full_dense_core": 1.0,
            "beats_iso_param_lowrank_or_pruned_null": True,
            "rel_ppl_gain_pct_vs_lowrank_null": 6.0,
            "weight_traffic_reduction_x": 8.0,
        }
        r_full = _run({"H11": {"metrics": full_only}}, seeds=5, scale="scale1")["results"]["H11"]
        self.assertEqual(
            (r_full["verdict"], r_full["kill_gate"], r_full["promotion"]),
            ("NOT_TESTED_AS_REGISTERED", "UNTESTED", "MET"),
        )
        self.assertEqual(r_full["kill_metrics_missing"], ["val_ppl_loss_pct_vs_iso_flop_dense_core"])

    def test_nonfinite_and_unknown_scale_are_rejected(self):
        with self.assertRaises(ValueError):
            _run({"H7": {"metrics": {"retained_base_accuracy_pct": float("nan"), "beats_a0_null_on_pareto": True, "beats_random_orthogonal_null_on_pareto": True}}})
        with self.assertRaises(ValueError):
            _run({"H7": {"metrics": {"retained_base_accuracy_pct": float("inf")}}})
        with self.assertRaises(ValueError):
            _run({"H7": {"metrics": {"retained_base_accuracy_pct": "99"}}})
        with self.assertRaises(ValueError):
            _run({}, seeds=3, scale="scale99")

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
        self.assertEqual(met, ["H7"])
        self.assertEqual(rep["results"]["H2"]["promotion"], "NOT_MET")
        for hid in ("H3", "H5", "H11"):
            self.assertEqual(rep["results"][hid]["verdict"], "NOT_TESTED_AS_REGISTERED", hid)
            self.assertEqual(rep["results"][hid]["kill_gate"], "UNTESTED", hid)
            self.assertTrue(rep["results"][hid]["notes"], hid)
        self.assertNotIn("PROMOTED", {r["verdict"] for r in rep["results"].values()})
        self.assertIn("| H7 | KILL_GATE_MET |", gate_check.to_markdown(rep))


if __name__ == "__main__":
    unittest.main()
