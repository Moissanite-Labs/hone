"""Compile in a temporary directory and replay exact transcripts against both builds."""

import os
import unittest
from itertools import product
from pathlib import Path
from subprocess import PIPE, run
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import nonlinear
from pencils import SHIFTS, tree


def requests():
    for n, (a, b) in SHIFTS.items():
        for tweak, depth in ((0, 18), (0, 5), (-4, 18), (8192, 8), (-8192, 8)):
            yield (n, a, b, tweak, depth)
        for i in range(24):
            yield (n, i * 67 % 161 - 80, i * 13 % 161 - 80, i % 5 - 1, 18)
    yield (2, 0, 0, -1, 12)
    yield (4, 80, 80, 0, 32)
    yield (3, -80, -80, -1, 32)
    yield (4, -80, 80, 0, 0)


def transcript():
    inputs, expected = [], []
    for p in requests():
        inputs.append("B " + " ".join(map(str, p)))
        result, trace = tree(*p)
        expected.extend(trace)
        expected.append(result.verdict)
    # Cross zero, exact contact, a singular derivative, both signs and extreme inputs.
    images = list(
        product(
            (-4096, -384, -1, 0, 1, 17, 384, 4096),
            (1, 4, 48, 192, 4096),
            (-4096, -816, -768, 0, 768, 777, 1600, 4096),
            (-4096, -256, 0, 256, 4096),
        )
    )
    images.extend((m, 4, 1600, -240) for m in (-1011, 293, 477))
    images.append((-1050, 4, 1600, -288))
    for m, r, g, h in images:
        inputs.append(f"K {m} {r} {g} {h}")
        image = nonlinear.screen(m, r, g, h)
        if image is None:
            expected.append("singular")
        else:
            lo, hi, unique = image
            expected.append(
                f"{lo.numerator}/{lo.denominator} {hi.numerator}/{hi.denominator} {int(unique)}"
            )
    return tuple(("\n".join(lines) + "\n").encode("ascii") for lines in (inputs, expected))


class CrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.binaries = []
        for flags in (
            ["-O3"],
            [
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-fno-sanitize-recover=all",
                "-no-pie",
            ],
        ):
            binary = Path(folder.name) / flags[0][1:]
            run(
                [
                    os.environ.get("CC", "cc"),
                    "-std=c11",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    *flags,
                    Path(__file__).with_name("screen.c"),
                    "-o",
                    binary,
                ],
                check=True,
            )
            cls.binaries.append(binary)

    def execute(self, binary, *args, data=b"", status=0):
        p = run([binary, *args], input=data, stdout=PIPE, stderr=PIPE, timeout=30)
        self.assertEqual(p.returncode, status, p.stderr)
        self.assertEqual(p.stderr, b"invalid screen request\n" if status else b"")
        return p.stdout

    def test_transcripts(self):
        data, expected = transcript()
        for binary in self.binaries:
            actual = self.execute(binary, data=data)
            if actual != expected:
                for index, (a, b) in enumerate(
                    zip(actual.splitlines(), expected.splitlines(), strict=False)
                ):
                    self.assertEqual(a, b, f"output line {index + 1}")
                self.fail(f"length mismatch {len(actual)} vs {len(expected)}")

    def test_input_guards(self):
        for binary in self.binaries:
            for bad in (
                b"K -4097 1 0 0",
                b"K 0 0 1 0",
                b"K 0 4097 0 0",
                b"K 0 1 4097 0",
                b"K 0 1 0 4097",
                b"K 0 1 0 0 extra",
                b"K 1 0",
                b"K 0 1 0 " + b"9" * 100,
                b"B 1 0 0 0 2",
                b"B 4 81 0 0 2",
                b"B 2 0 0 0 33",
                b"B 4 0 0 -8193 1",
                b"B 2 0 0 0 -1",
                b"X",
                b"",
                b"K" * 200,
            ):
                self.assertEqual(self.execute(binary, data=bad + b"\n", status=2), b"")

    def test_throughput(self):
        # Time the whole process. Compare all counts/checksums across builds.
        for work in ("boxes", "roots"):
            start = perf_counter_ns()
            result = self.execute(self.binaries[0], work)
            elapsed = perf_counter_ns() - start
            count, checksum = map(int, result.split())
            self.assertGreater(count, 2000000)
            self.assertNotEqual(checksum, 0)
            self.assertEqual(self.execute(self.binaries[1], work), result)
            print(
                f"O3 {work}   {count:,} visits   {count * 10**9 // elapsed:,}/s   checksum {checksum}"
            )
