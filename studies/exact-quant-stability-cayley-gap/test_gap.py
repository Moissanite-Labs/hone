"""Check both endpoints against the generator actions, including failure cases."""

import unittest
from dataclasses import replace
from fractions import Fraction as Q

import gap


class GapTests(unittest.TestCase):
    def test_controls(self):
        for walk, expected in (
            (gap.cube(), (0, Q(16, 7), 12, 12, 16)),
            (gap.symmetric(), (3, Q(25, 27), 3, Q(15, 4), Q(27, 5))),
            (gap.symmetric(True), (3, Q(4, 3), 3, 5, 6)),
        ):
            with self.subTest(walk=walk):
                bounds = gap.certify(walk)
                self.assertEqual(bounds, gap.Bounds(*expected))
                self.assertGreater(bounds.both, max(expected[:-1]))

    def test_sharpness(self):
        for walk, probe, actual in (
            (gap.cube(), (1, -1, 0, 0, 0, 0, 0, 0), 16),
            (gap.symmetric(True), (1, -1, 0), 6),
            (gap.symmetric(), (1, 0, 0, -1, 0, 0), 6),
        ):
            # Independent verification of L = actual*P (+ 6*P_sign on S3).
            n = len(probe)
            for i in range(n):
                for j in range(n):
                    value = sum(2 * (i == j) - (a[i] == j) - (b[i] == j) for a, b in walk.pairs)
                    target = actual * ((i == j) - Q(1, n))
                    if walk.v:
                        target += walk.v[i] * walk.v[j]
                    self.assertEqual(value, target)
            S, m, T = gap.moments(walk, probe)
            self.assertEqual((S, m, T), (2 * walk.s, 2 * actual, 2 * walk.t))
            bound = gap.certify(walk).both
            if walk.v:
                self.assertLess(bound, actual)
                self.assertEqual(gap.endpoint_ratio(walk, probe), Q(3, 2))
            else:
                self.assertEqual(bound, actual)
                self.assertEqual(gap.endpoint_ratio(walk, probe), walk.g)

    def test_saturation(self):
        w = gap.symmetric()
        self.assertEqual(gap.moments(w, w.v), (18, 72, 288))
        with self.assertRaisesRegex(ValueError, "saturated"):
            gap.endpoint_ratio(w, w.v)
        with self.assertRaisesRegex(ValueError, "saturated"):
            gap.endpoint_ratio(w, (1,) * 6)

    def test_single_endpoint_boundaries(self):
        # Each block flips a nonzero two-bit mask or holds, so D_c = 2 G_c.
        states = tuple(range(4))
        pairs = tuple((tuple(i ^ a for i in states), states) for a in (1, 2, 3))
        lower = gap.certify(gap.Walk(pairs, 2, 3, 2, 8))
        upper = gap.certify(gap.Walk(pairs, 1, 2, 2, 8))
        self.assertEqual(lower.both, lower.lower_only)
        self.assertEqual(upper.both, upper.upper_only)
        self.assertEqual((lower.both, upper.both), (4, 4))
        self.assertLess(lower.upper_only, 4)
        self.assertLess(upper.lower_only, 4)
        single = gap.Walk(pairs, 2, 2, 2, 8)
        tight = gap.certify(single)
        self.assertEqual((tight.both, tight.lower_only, tight.upper_only), (4, 4, 4))
        with self.assertRaisesRegex(ValueError, "saturated"):
            gap.endpoint_ratio(single, (1, -1, 0, 0))

    def test_invalid_and_loose_caps(self):
        for w in (gap.cube(), gap.symmetric(), gap.symmetric(True)):
            with self.assertRaisesRegex(ValueError, "endpoint"):
                gap.certify(replace(w, M=w.M - Q(1, 1000)))
            loose = gap.certify(replace(w, M=w.M + 1))
            self.assertLess(loose.both, gap.certify(w).both)
            self.assertGreater(loose.both, loose.lower_only)
        with self.assertRaisesRegex(ValueError, "endpoint"):
            gap.certify(replace(gap.symmetric(True), M=2))

    def test_bad_proofs(self):
        w = gap.symmetric()
        with self.assertRaisesRegex(ValueError, "support"):
            gap.certify(replace(w, s=4))
        with self.assertRaisesRegex(ValueError, "second moment"):
            gap.certify(replace(w, t=16))
        with self.assertRaisesRegex(ValueError, "endpoint"):
            gap.certify(replace(w, g=2))
        with self.assertRaisesRegex(ValueError, "involutive"):
            gap.certify(replace(gap.symmetric(True), pairs=(((1, 2, 0), (0, 2, 1)),)))
        with self.assertRaisesRegex(ValueError, "endpoint"):
            gap._psd_rank([[Q(0), Q(1)], [Q(1), Q(1)]])


if __name__ == "__main__":
    unittest.main()
