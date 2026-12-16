"""Mix the state channels across the eight registers after each tied update."""

import unittest
from fractions import Fraction as Q

import gap
import nonlinear
from pencils import BOX, SHIFTS, pencil, tree
from schur import characteristic, enclose, point_test


def lazy(walk, x):
    degree = 2 * len(walk.pairs)
    return tuple(
        (v + Q(sum(x[p[i]] for pair in walk.pairs for p in pair), degree)) / 2
        for i, v in enumerate(x)
    )


class MixedRegisters(unittest.TestCase):
    def setUp(self):
        self.walk = gap.cube()
        self.bounds = gap.certify(self.walk)
        self.twice_degree = 4 * len(self.walk.pairs)
        self.factor = 1 - self.bounds.both / self.twice_degree

    def test_disagreement(self):
        self.assertEqual(self.factor, Q(3, 7))
        for i in range(8):
            x = tuple(int(j == i) - Q(1, 8) for j in range(8))
            self.assertEqual(lazy(self.walk, x), tuple(self.factor * v for v in x))
        # On a disagreement mode the linear block is (3/7) A. Check a
        # common sup-norm bound for the entire box, including the witness.
        for n, (a, b) in SHIFTS.items():
            matrix = pencil(n, a, b, 0)
            rows = matrix(*BOX)
            norm = max(
                sum(max(abs(enclose(z).lo), abs(enclose(z).hi)) for z in row) for row in rows
            )
            self.assertLess(self.factor * norm, 1)
            matrix_at_witness = matrix(*tree(n, a, b, 0, 18)[0].witness)
            coeff = characteristic(matrix_at_witness)
            self.assertEqual(point_test(coeff, 1 / self.factor), "inside")
            self.assertEqual(point_test(coeff), "outside")

    def test_synchronisation_and_oscillation(self):
        # Pairwise deviations contract despite two different stable equilibria.
        gain = nonlinear.FOLD_GAIN
        self.assertEqual(self.factor * max(gain, Q(3, 4)), Q(25, 28))
        for bound in (self.bounds.lower_only, self.bounds.upper_only):
            self.assertGreater((1 - Q(bound, self.twice_degree)) * gain, 1)
        self.assertEqual(len(nonlinear.branches(-Q(5, 16))), 3)
        # A synchronised flip is invisible to the mean-zero gap.
        for x in (Q(1, 4), -Q(1, 4)):
            y = -x / 6
            self.assertEqual(lazy(self.walk, (nonlinear.gate(x, -Q(17, 16)),) * 8), (-x,) * 8)
            self.assertEqual(lazy(self.walk, (x / 4 + y / 2,) * 8), (-y,) * 8)
