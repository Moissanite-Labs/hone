"""Independent checks of the rounded alphabets, C witnesses and CPU scan."""

from collections import Counter
import csv
from fractions import Fraction
import io
from itertools import combinations
import json
from math import factorial
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from studies.gt_expander_state import exact_q_gt as gt, neural_study as study, report, symmetric

ROOT = Path(gt.__file__).parent
CERT = json.loads((ROOT / "cert_summary.json").read_bytes())


class ExactTests(unittest.TestCase):
    def test_rebuild_in_matching_isolated_mode(self):
        flags = ["-I", "-B"]
        if sys.flags.optimize:
            flags.append("-O")
        if "error" in sys.warnoptions:
            flags.extend(["-W", "error"])
        subprocess.run(["/usr/bin/python3", *flags, str(ROOT / "exact_q_gt.py"), "--check"],
                       check=True)

    def test_dilation_against_explicit_powers(self):
        # A nonsymmetric input distinguishes XX* from X^2.
        rows = [[1, -3], [2, 0]]
        block = [[0, 0, 1, -3], [0, 0, 2, 0], [1, 2, 0, 0], [-3, 0, 0, 0]]
        degree = gt.gt_degree(1, 4)
        self.assertEqual(degree, 13)
        power = [[int(i == j) for j in range(4)] for i in range(4)]
        expected = 0
        for i in range(degree + 1):
            if i % 2 == 0:
                trace = sum(power[j][j] for j in range(4))
                expected += 2 * trace * (factorial(degree) // factorial(i)) * 5**(degree-i)
            power = [[sum(a*b for a, b in zip(row, col)) for col in zip(*block)]
                     for row in power]
        self.assertEqual(gt.dilation_score(rows, degree, 5), expected)

    def test_symmetric_walks(self):
        for name, order in (("S4", 24), ("A5", 60), ("S5", 120), ("PSL27", 168), ("A6", 360)):
            data = CERT[name]
            table = symmetric.multiplication(symmetric.elements(name))
            self.assertEqual(len(table), order)
            self.assertEqual(data["degree"], gt.gt_degree(data["q"], order-1))
            self.assertEqual(sorted(set(data["generators"])), data["generators"])
            for entry in [data] + ([data["byte_map"]] if name == "PSL27" else []):
                labels = entry["generators"]
                self.assertNotIn(0, labels)
                self.assertEqual(Counter(labels), Counter(table[x].index(0) for x in labels))
                counts = [1] + [0] * (order-1)
                for _ in range(entry["steps"]):
                    nxt = [0] * order
                    for i, count in enumerate(counts):
                        for x in labels:
                            nxt[table[i][x]] += count
                    counts = nxt
                self.assertEqual(counts[0], entry["closed_walks"])
                self.assertEqual(order * counts[0] - sum(counts), entry["trace"])
                self.assertLessEqual(4**entry["steps"] * entry["trace"], sum(counts))
        self.assertEqual(len(CERT["A6"]["generators"]), 256)
        self.assertEqual(Counter(Counter(CERT["PSL27"]["byte_map"]["generators"]).values()),
                         {1: 78, 2: 89})

    def test_even_indices_and_cycle_subgroups(self):
        rng = Random(17)
        for n in (8, 12):
            size = factorial(n) // 2
            cases = range(size) if n == 8 else [0, 1, size-2, size-1] + rng.sample(range(size), 4096)
            for i in cases:
                self.assertEqual(gt.rank_even(gt.unrank_even(n, i)), i)
            with self.assertRaises(ValueError):
                gt.unrank_even(n, size)
            identity = bytes(range(n))
            powers = set()
            images = list(map(bytes, CERT[f"a{n}"]["generators"]))
            self.assertEqual(len(images), 256)
            for g in images:
                self.assertEqual(sorted(g), list(identity))
                self.assertEqual(sum(i == x for i, x in enumerate(g)), 1)
                cur = identity
                for _ in range(n-2):
                    cur = gt.compose(cur, g)
                    self.assertNotIn(cur, powers)
                    self.assertNotEqual(cur, identity)
                    powers.add(cur)
                self.assertEqual(gt.compose(cur, g), identity)
            self.assertFalse(any(gt.compose(x, y) == gt.compose(y, x)
                                 for x, y in combinations(images, 2)))
        with self.assertRaises(ValueError):
            gt.rank_even([1, 0])

    def test_regular_bound_and_reject_bad_alphabets(self):
        data = CERT["a8"]["regular"]
        trace = 20160 * data["closed"] - 256**data["steps"]
        self.assertEqual(trace, data["nontrivial_trace"])
        self.assertTrue(0 < 4**data["steps"] * trace <= 256**data["steps"])
        with self.assertRaises(ArithmeticError):
            gt.regular_certificate([bytes(range(8))])
        with self.assertRaises(ArithmeticError):
            gt.triple_certificate([bytes(range(12))])
        self.assertEqual(CERT["a12"]["regular"]["triples"], 220)

    def test_meet_in_the_middle_matches_direct_products(self):
        images = CERT["a8"]["generators"][:8]
        for a, b, c in ((1, 2, 3), (0, 0, 0)):
            hits = 0
            for x in range(8):
                for y in range(8):
                    if x == y:
                        continue
                    for z in range(8):
                        clean = gt.compose(images[x], gt.compose(images[y], images[z]))
                        other = gt.compose(images[x^a], gt.compose(images[y^b], images[z^c]))
                        hits += clean == other
            self.assertEqual(gt.differential_count(images, (a, b, c)), hits)
        triples = CERT["a8"]["retrieval_triples"]
        for attack in ("crc16", "fnv16"):
            self.assertTrue(0 < 100 * triples[attack] < triples["total"])


class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            exe = str(Path(tmp) / "bench")
            subprocess.run(["cc", "-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            str(ROOT / "csrc/gt_state_bench.c"), "-o", exe], check=True)
            out = subprocess.check_output([exe, "--check"], text=True)
        cls.rows = list(csv.DictReader(io.StringIO(out)))
        cls.index = {(r["suite"], r["arm"], int(r["k"])): r for r in cls.rows}

    def test_exact_replay_and_attacks(self):
        with (ROOT / "kernel.csv").open() as stream:
            self.assertEqual(self.rows, [r for r in csv.DictReader(stream) if r["suite"] != "SPEED"])

        def hits(suite, arm, k=1):
            return int(self.index[suite, arm, k]["collisions"])

        for k in (1, 8, 64):
            self.assertEqual(hits("S1", "HX03", k), 256)
            self.assertEqual(hits("S1", "HX04-Z256", k), 0)
        self.assertEqual(hits("S5", "GT-PSL"), 89)
        for arm in ("HX04-Z256", "XOR8", "XOR16", "XOR32"):
            self.assertEqual(hits("S2", arm), 32640)
        for width in (8, 16, 32):
            self.assertEqual(hits(f"S3-{width}", f"CRC{width}"), 1024)
            suffix = "" if width == 8 else "-word"
            for arm in ("HX04-Z256" if width == 8 else f"SUM{width}", f"XOR{width}", f"FNV{width}"):
                self.assertEqual(hits(f"S4-{width}", arm + suffix), 2048)
            if width != 8:
                self.assertLess(hits(f"S4-{width}", f"FNV{width}"), 2048)
        for arm in ("GT-A8", "GT-A12"):
            for suite in ("S2", "S5"):
                self.assertEqual(hits(suite, arm), 0)
                self.assertEqual(int(self.index[suite, arm, 1]["trials"]), 32640)
            for r in self.rows:
                if r["arm"] == arm and r["suite"].startswith(("S3", "S4")):
                    self.assertLess(100 * int(r["collisions"]), int(r["trials"]))

    def test_word_witnesses_replay_in_python(self):
        for arm, length in (("GT-PSL", 1), ("GT-A8", 2), ("GT-A12", 2)):
            row = self.index["S6", arm, 1]
            self.assertEqual(int(row["length"]), length)
            self.assertGreater(int(row["queries"]), 0)
            self.assertNotEqual(row["left"], row["right"])
            if arm == "GT-PSL":
                labels = CERT["PSL27"]["byte_map"]["generators"]
                self.assertEqual(labels[int(row["left"], 16)], labels[int(row["right"], 16)])
            else:
                images = CERT[arm[3:].lower()]["generators"]
                products = []
                for side in ("left", "right"):
                    x, y = bytes.fromhex(row[side])
                    products.append(gt.compose(images[x], images[y]))
                self.assertEqual(*products)


class ScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        study.configure()

    def test_all_prefixes_both_alphabets(self):
        rng = torch.Generator().manual_seed(17)
        for n in (8, 12):
            table = torch.tensor(CERT[f"a{n}"]["generators"])
            for depth in (1, 2, 9, 31, 64, 1024):
                tokens = torch.randint(256, (3, depth), generator=rng)
                images = table[tokens]
                state = torch.arange(n).expand(3, n)
                serial = []
                for step in images.unbind(1):
                    state = state.gather(-1, step)
                    serial.append(state)
                self.assertTrue(torch.equal(study.permutation_scan(images), torch.stack(serial, 1)))

    def test_differentials_in_retrieval(self):
        rng = torch.Generator().manual_seed(29)
        for depth in (8, 17, 64, 1024):
            words, labels = study.retrieval(depth, 8, rng)
            self.assertEqual(tuple(words.shape), (8, 5, depth + 64))
            self.assertTrue(torch.equal(words[torch.arange(8), 1 + labels], words[:, 0]))
            self.assertTrue((words[:, 1:] == words[:, :1]).all(-1).sum(1).eq(1).all())
            self.assertTrue((words[..., -64:] == torch.tensor(list((b"ABCDEFGIL"*8)[:64]))).all())
            for arm in ("Z256", "XOR", "CRC16", "FNV16-word"):
                codes = study.register(arm, words.flatten(0, 1)).view(8, 5)
                self.assertTrue(((codes[:, :1] == codes[:, 1:]).sum(1) >= 2).all())
            byte_fnv = study.register("FNV16", words.flatten(0, 1)).view(8, 5)
            # Byte-wise FNV16 is not defeated by the word-MSB foil.
            self.assertTrue(((byte_fnv[:, :1] == byte_fnv[:, 1:]).sum(1) == 1).all())
        # Byte-wise FNV16 matches the C benchmark recurrence (0x9dc5, * 403 mod 2^16).
        sample_bytes = b"HONE4ABCDEFGIL"
        expected = 0x9DC5
        for b in sample_bytes:
            expected = ((expected ^ b) * 403) & 0xFFFF
        self.assertEqual(study.fnv16(sample_bytes), expected)
        self.assertNotEqual(study.fnv16(sample_bytes), study.fnv16_word(sample_bytes))

    def test_graph_resets_preserve_first_write_and_target(self):
        def draw(burst):
            return study.graph(64, 12, torch.Generator().manual_seed(43), burst)
        clean, expected = draw(0)
        attacked, trace = draw(64)
        self.assertTrue(torch.equal(trace, expected))
        self.assertTrue(torch.equal(attacked.keys[:, 8:], clean.keys.repeat(1, 8)))
        self.assertTrue((attacked.values[:, 8:] != clean.values.repeat(1, 8)).all())
        model = study.CayleyHybrid()
        self.assertTrue(torch.equal(model("B+", clean), model("B+", attacked)))

    def test_gradient_and_real_inductor_graph(self):
        torch.random.default_generator.manual_seed(17)
        model = study.CayleyHybrid()
        words, target = study.retrieval(17, 16, torch.Generator().manual_seed(29))
        torch.nn.functional.cross_entropy(model("D+", words), target).backward()
        for param in (model.cell[0].weight, model.answer.weight):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        receipt = study.check_graph()
        self.assertEqual((receipt["graphs"], receipt["breaks"]), (1, 0))
        self.assertLess(receipt["max_abs"], 1e-5)
        stored = json.loads((ROOT / "compile.json").read_text())
        for key in ("graphs", "breaks", "shape", "seed", "arm"):
            self.assertEqual(receipt[key], stored[key])
        self.assertLess(stored["max_abs"], 1e-5)

    def test_results_cover_the_full_matrix(self):
        with (ROOT / "neural.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        cells = {(int(r["seed"]), r["arm"], r["task"], int(r["depth"]), int(r["burst"])): r
                 for r in rows}
        self.assertEqual(len(cells), len(rows))
        self.assertTrue(report.neural_gate(rows))
        self.assertEqual(report.accuracy(rows, "FNV16-word", ("D+",)), Fraction(70, 144))
        self.assertEqual(report.accuracy(rows, "FNV16", ("D+",)), Fraction(129, 144))
        self.assertEqual(report.accuracy(rows, "GT-A8", ("D+",)), Fraction(142, 144))
        for arm in study.ARMS:
            model = (study.SequenceModel(arm) if arm in ("CoT", "GRU")
                     else study.CayleyHybrid(arm))
            params = sum(p.numel() for p in model.parameters())
            self.assertLessEqual(abs(params - 30012), 0.05 * 30012)
            for seed in study.SEEDS:
                for task in ("B+", "D+"):
                    for depth in study.ID + study.OOD:
                        r = cells[seed, arm, task, depth, 64]
                        self.assertEqual(int(r["params"]), params)
                        self.assertEqual(int(r["n"]), study.EVAL)
                        for key in ("hits", "null_hits"):
                            self.assertTrue(0 <= int(r[key]) <= study.EVAL)
        for seed in study.SEEDS:
            for task, depth, burst in (*study.conditions(), *study.extra_stacks()):
                row = cells[seed, "GT-A8", task, depth, burst]
                self.assertEqual(int(row["n"]), study.N)
                self.assertEqual(row["hits"], row["n"])
