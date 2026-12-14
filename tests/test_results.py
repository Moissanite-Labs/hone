"""Check that the published counts suffice to audit each gate.

Live three-seed hybrid retraining, OOD A/A+/B/C/C+ accuracy replay, and CPU
Inductor full-graph compilation run via `python -I -B -m studies.latent_core.verify`
in `.github/workflows/latent-core.yml`. This module audits the committed five-arm
matrix (`results.csv`, `null_check.csv`, `compile.json`) for internal consistency
and gate arithmetic.
"""

import json
from pathlib import Path
import unittest

from studies.latent_core import report
from studies.latent_core.cost import flops, tokens
from studies.latent_core.study import BURST, N, conditions, extra_stacks
from studies.latent_core.tasks import OOD_DEPTHS, SLOTS
from studies.latent_core.train import ARMS, SEEDS


class ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(report.__file__).parent
        cls.rows = report.load(cls.folder / "results.csv")
        cls.index = {(r["seed"], r["task"], r["depth"], r["burst"], r["arm"]): r
                     for r in cls.rows}

    def test_all_paired_cells_and_costs(self):
        self.assertEqual(len(self.rows), len(self.index))
        expected = len(list(conditions())) * len(ARMS) + len(list(extra_stacks()))
        self.assertEqual(len(self.rows), len(SEEDS) * expected)
        for arm, constructor in ARMS.items():
            params = sum(p.numel() for p in constructor().parameters())
            cases = list(conditions())
            if arm == "hybrid":
                cases.extend(extra_stacks())
            for seed in SEEDS:
                for task, d, burst in cases:
                    row = self.index[seed, task, d, burst, arm]
                    slots = self.index.get((seed, task, d, burst, "slots"))
                    self.assertEqual(row["n"], N)
                    self.assertTrue(0 <= row["null_hits"] <= N)
                    self.assertTrue(0 <= row["arm_only"] <= row["hits"] <= N)
                    self.assertTrue(0 <= row["slots_only"] <= N - row["hits"])
                    if slots:
                        self.assertEqual(row["arm_only"] - row["slots_only"],
                                         row["hits"] - slots["hits"])
                    self.assertEqual(row["params"], params)
                    self.assertEqual(row["flops"], flops(arm, task, d, burst))
                    self.assertEqual(row["tokens"], tokens(arm, task, d, burst))
                    traffic = max(0, d - SLOTS) if arm == "hybrid" and task == "C" else 0
                    self.assertEqual((row["spills"], row["restores"]), (traffic, traffic))
                    if arm == "cot" and task == "C" and burst:
                        self.assertTrue(0 <= row["benign_hits"] <= N)
                    else:
                        self.assertEqual(row["benign_hits"], -1)
                    self.assertGreater(row["ns"], 0)

    def test_hybrid_gate_and_full_recovery_interval(self):
        self.assertTrue(report.unified_gate(self.rows))
        for row in self.rows:
            if row["arm"] == "hybrid":
                self.assertEqual(row["hits"], N)
        joint = [r for r in report.suite(self.rows, "C+")
                 if r["arm"] == "cot" and r["depth"] in OOD_DEPTHS]
        self.assertEqual(sum(r["benign_hits"] for r in joint), len(joint) * N)
        self.assertEqual(sum(r["hits"] for r in joint), 302)
        for seed in SEEDS:
            for d in (*range(1, 65), 128):
                clean = self.index[seed, "C", d, 0, "hybrid"]
                attack = self.index[seed, "C", d, BURST, "hybrid"]
                self.assertEqual(clean["null_hits"], attack["null_hits"])

    def test_overflow_costs_include_every_copy(self):
        self.assertEqual(tokens("cot", "C", 64, BURST), 192)
        for arm in ("cot", "direct", "gru"):
            self.assertGreater(flops(arm, "C", 64, BURST), flops(arm, "C", 64))
        for task in ("A", "B"):
            self.assertLessEqual(flops("hybrid", task, 64), flops("slots", task, 64))

    def test_gates_from_raw_counts(self):
        for task, burst, passed in (("A", 0, False), ("A", BURST, True), ("B", 0, False)):
            rows = [r for r in self.rows if r["task"] == task and r["burst"] == burst
                    and r["depth"] in OOD_DEPTHS]
            self.assertEqual(report.compare(rows)[2], passed)
        for seed in SEEDS:
            crossing = report.crossover([r for r in self.rows if r["seed"] == seed])
            self.assertEqual(crossing[0], 9)
        self.assertEqual(report.crossover(self.rows), (9, 143, 0))

    def test_independent_null_replay(self):
        rows = report.load(self.folder / "null_check.csv")
        for r in rows:
            original = self.index[r["seed"], "C", r["depth"], 0, "cot"]
            self.assertEqual(original["null_hits"], r["null_hits"])

    def test_held_out_compile_receipt(self):
        receipt = json.loads((self.folder / "compile.json").read_text())
        self.assertTrue(receipt["exact_replay"])
        self.assertEqual(receipt["backend"], "inductor")
        self.assertEqual(receipt["arm"], "hybrid")
        self.assertEqual(receipt["seeds"], list(SEEDS))
        self.assertEqual(receipt["compile_seed"], SEEDS[0])
        self.assertEqual(receipt["ood_hybrid_total"], len(SEEDS) * len(report.SUITES) * len(OOD_DEPTHS) * N)
        self.assertEqual(receipt["ood_hybrid_hits"], receipt["ood_hybrid_total"])
        for task in report.SUITES:
            check = receipt["checks"][task]
            depth = SLOTS + 1 if task.startswith("C") else 4
            records = depth if task.startswith("C") else SLOTS
            self.assertEqual(check["depth"], depth)
            self.assertEqual(check["records"], records + (BURST if "+" in task else 0))
            self.assertEqual((check["graphs"], check["breaks"]), (1, 0))
            self.assertLess(check["max_abs"], 1e-5)
