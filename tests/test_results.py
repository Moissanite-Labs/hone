"""Check that the published counts suffice to audit each gate."""

import json
from pathlib import Path
import unittest

from studies.latent_core import report
from studies.latent_core.cost import flops, tokens
from studies.latent_core.study import BURST, N, conditions
from studies.latent_core.tasks import OOD_DEPTHS, TASKS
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
        self.assertEqual(len(self.rows), len(SEEDS) * len(list(conditions())) * len(ARMS))
        for arm, constructor in ARMS.items():
            params = sum(p.numel() for p in constructor().parameters())
            for seed in SEEDS:
                for task, d, burst in conditions():
                    row = self.index[seed, task, d, burst, arm]
                    slots = self.index[seed, task, d, burst, "slots"]
                    self.assertEqual(row["n"], N)
                    self.assertTrue(0 <= row["null_hits"] <= N)
                    self.assertTrue(0 <= row["arm_only"] <= row["hits"] <= N)
                    self.assertTrue(0 <= row["slots_only"] <= N - row["hits"])
                    self.assertEqual(row["arm_only"] - row["slots_only"],
                                     row["hits"] - slots["hits"])
                    self.assertEqual(row["params"], params)
                    self.assertEqual(row["flops"], flops(arm, task, d, burst))
                    self.assertEqual(row["tokens"], tokens(arm, task, d))
                    self.assertGreater(row["ns"], 0)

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
        for task in TASKS:
            check = receipt["checks"][task]
            self.assertEqual((check["graphs"], check["breaks"]), (1, 0))
            self.assertLess(check["max_abs"], 1e-5)
