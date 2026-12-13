import os
import sys
import tempfile
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import braid


class CleanCertificateTest(unittest.TestCase):
    def test_clean_case_passes(self):
        ok, reasons, stats = braid.verify(braid.clean_case())
        self.assertTrue(ok, reasons)
        self.assertEqual(stats["header_bytes"], 24)
        self.assertEqual(stats["cache_slots"], 8)
        self.assertEqual(stats["cache_distinct"], 8)
        self.assertEqual(stats["birkhoff_margin"], 0)
        self.assertEqual(stats["birkhoff_den"], 131072)
        self.assertTrue(all(v > 0 for v in stats["heff_minors"]))
        self.assertEqual(stats["pcwsc_spd"], 1)
        self.assertEqual(stats["doorbell_ok"], 1)
        self.assertEqual(stats["displacement_min"], "7/4")
        self.assertEqual(stats["kv_mispairs_modulo"], 0)
        self.assertEqual(stats["kv_mispairs_contiguous"], 30)

    def test_fixture_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fixture.txt")
            braid.write_fixture(braid.clean_case(), path)
            ok, reasons, _stats = braid.verify(braid.read_fixture(path))
            self.assertTrue(ok, reasons)


class MutantTest(unittest.TestCase):
    def test_all_mutants_rejected(self):
        report = braid.mutant_report()
        self.assertEqual(report["mutants_total"], 60)
        self.assertEqual(report["mutants_killed"], 60)
        self.assertEqual(report["false_accepts"], [])

    def test_representative_reasons(self):
        expectations = {
            0: "cache_collision",
            11: "doorbell_epoch",
            22: "birkhoff_negative",
            33: "heff_mismatch",
            44: "header_den",
            55: "slot_count",
        }
        for mid, reason in expectations.items():
            ok, reasons, _stats = braid.verify(braid.mutant_case(mid))
            self.assertFalse(ok, mid)
            self.assertIn(reason, reasons, (mid, reasons))


class AblationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {r["name"]: r for r in braid.ablation()}

    def rollout(self, name):
        return Fraction(self.rows[name]["rollout_sse"])

    def test_full_braid_is_best(self):
        full = self.rollout("full_braid")
        for name in ("baseline_rtn_raw_aliased", "pcwsc_only",
                     "birkhoff_only", "doorbell_only", "single_pass_pcwsc",
                     "adv_overdamped_a16", "adv_negative_a",
                     "adv_unscaled_birkhoff", "adv_aliased_kv"):
            self.assertLess(full, self.rollout(name), name)

    def test_doorbell_is_largest_single_guard(self):
        base = self.rollout("baseline_rtn_raw_aliased")
        gains = {}
        for name in ("pcwsc_only", "birkhoff_only", "doorbell_only"):
            gains[name] = 1 - self.rollout(name) / base
        self.assertEqual(max(gains, key=gains.get), "doorbell_only")

    def test_adversarial_cases_hurt(self):
        full = self.rollout("full_braid")
        self.assertGreater(self.rollout("adv_overdamped_a16"), full)
        self.assertGreater(self.rollout("adv_negative_a"), full)
        self.assertGreater(self.rollout("adv_unscaled_birkhoff"), full)
        self.assertGreater(self.rollout("adv_aliased_kv"), full)
        # Over-damping is worse than plain rounding with the doorbell on.
        self.assertGreater(self.rollout("adv_overdamped_a16"),
                           self.rollout("doorbell_only"))


if __name__ == "__main__":
    unittest.main()
