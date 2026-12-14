"""Exercise gate boundaries independently of the published measurements."""

from itertools import product
import unittest

from studies.latent_core import report


class GateTests(unittest.TestCase):
    def setUp(self):
        # All inequalities hold at equality. Only d=64 meets the time gates.
        self.rows = []
        for name, arm, seed, depth in product(report.SUITES, report.ARMS, (17, 29, 43), report.OOD):
            factor = 3 if name == "B" else 4
            self.rows.append(dict(task=name[0], burst=64 if "+" in name else 0, arm=arm,
                                  seed=seed, depth=depth, n=100, hits=95 if arm == "hybrid" else 45,
                                  ns=100 * factor if arm == "cot" and depth == 64 else 100))

    def test_inclusive_thresholds_and_excluded_depths(self):
        for depth in (8, 9, 13, 63, 128):
            self.rows.append(dict(task="C", burst=64, arm="hybrid", seed=17,
                                  depth=depth, n=100, hits=0, ns=10000))
        self.assertTrue(report.unified_gate(self.rows))

    def test_both_margins_required_on_joint_task(self):
        for arm in ("slots", "cot"):
            with self.subTest(arm=arm):
                row = next(r for r in report.suite(self.rows, "C+") if r["arm"] == arm)
                row["hits"] += 1
                self.assertFalse(report.unified_gate(self.rows))
                row["hits"] -= 1

    def test_clean_accuracy_and_median_speed_required(self):
        row = next(r for r in report.suite(self.rows, "A") if r["arm"] == "hybrid")
        row["hits"] -= 1
        self.assertFalse(report.unified_gate(self.rows))
        row["hits"] += 1
        graph = [r for r in report.suite(self.rows, "B") if r["depth"] == 64 and r["arm"] == "cot"]
        graph[0]["ns"] -= 1
        self.assertTrue(report.unified_gate(self.rows))
        graph[1]["ns"] -= 1
        self.assertFalse(report.unified_gate(self.rows))

    def test_missing_cell_cannot_pass(self):
        with self.assertRaises(ValueError):
            report.unified_gate(self.rows[:-1])
