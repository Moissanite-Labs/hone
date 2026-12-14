"""Check the full feedback matrices separately from the reduced Jury screens."""

import unittest
from fractions import Fraction as Q
from itertools import product

from pencils import BASE, BOX, MARGIN, SHIFTS, U, pencil, tree
from schur import (
    Interval,
    Result,
    certify,
    characteristic,
    determinant,
    point_test,
    schur_matrix,
)


class Algebra(unittest.TestCase):
    def test_schur_form(self):
        for coeff, verdict in (
            ([2, -1], "inside"),
            ([-2, 1], "inside"),
            ([1, -1], "boundary"),
            ([1, -4, 6, -4, 1], "boundary"),
            ([1, 0, 1, 0], "boundary"),
            ([1, 2, 0, 1], "outside"),
            ([2, -5, 2], "outside"),
            ([5, -8, 4], "inside"),
            ([1, -2, 0], "outside"),
            ([1, 0, 0, 2], "outside"),
            ([9, 1, -2, 3, -1], "inside"),
            ([1, 1, 0, 2, 0], "outside"),
        ):
            self.assertEqual(point_test(coeff), verdict)
            h = schur_matrix(coeff)
            minors = [determinant([row[:k] for row in h[:k]]) for k in range(1, len(coeff))]
            self.assertEqual(all(m > 0 for m in minors), verdict == "inside")
        for radius, decision in ((Q(1, 3), "outside"), (Q(1, 2), "boundary"), (Q(2, 3), "inside")):
            self.assertEqual(point_test([4, 0, 1], radius), decision)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            characteristic([[0, 1]])
        with self.assertRaises(TypeError):
            characteristic([["1"]])
        with self.assertRaises(ValueError):
            point_test([0, 1])
        with self.assertRaises(TypeError):
            tree(2, 0, 0, -1, Q(1, 2))
        with self.assertRaises(ValueError):
            certify(lambda x: [[x]], BOX[:1], 0, 1)

    def test_generic_cover(self):
        # A non-normal shear, cancellation in det A forces subdivision.
        def family(x):
            return [[x, 2], [-Q(1, 8), -x]]

        box = [Interval(-Q(1, 2), Q(1, 2))]
        self.assertEqual(certify(family, box, Q(1, 4), 0), Result("unresolved"))
        self.assertEqual(certify(family, box, Q(1, 4), 6), Result("stable", Q(1, 4)))
        self.assertEqual(certify(lambda x: [[Q(15, 16)]], box), Result("stable", Q(1, 32)))
        for a in (1, Q(15, 16)):
            self.assertEqual(certify(lambda x, a=a: [[a]], box, Q(1, 8), 3), Result("unresolved"))
        self.assertEqual(
            certify(lambda x: [[x + 2]], box, Q(1, 8), 0), Result("unstable", witness=(0,))
        )

    def test_generic_interior(self):
        # Scale the error window around a miss to exercise the generic bisection.
        matrix = pencil(3, *SHIFTS[3], 0)
        box = (Interval(-Q(53, 512), -Q(37, 512)), Interval(Q(37, 512), Q(53, 512)))
        result = certify(matrix, box, MARGIN, 3)
        self.assertEqual(result.verdict, "unstable")
        self.assertEqual(point_test(characteristic(matrix(*result.witness))), "outside")


class Pockets(unittest.TestCase):
    def test_centre_corners_and_grids(self):
        for n, (a, b) in SHIFTS.items():
            matrix = pencil(n, a, b, 0)
            centre = matrix(0, 0)
            for row in centre:
                for x in row:
                    # Each is a signed integer of at most 24 bits times 2^-21.
                    self.assertEqual(Q(x * U).denominator, 1)
                    self.assertLess(abs(x * U), 1 << 24)
            self.assertNotEqual(sum(x * x for x in centre[0]), sum(row[0] ** 2 for row in centre))
            self.assertEqual(point_test(characteristic(centre)), "inside")
            corners = (BOX[0].lo, BOX[0].hi)
            for xy in product(corners, repeat=2):
                self.assertEqual(point_test(characteristic(matrix(*xy))), "inside")
            for size in (16, 32, 64):
                grid = [Q(i, 2 * (size - 1)) - Q(1, 4) for i in range(size)]
                for xy in product(grid, repeat=2):
                    self.assertEqual(point_test(characteristic(matrix(*xy))), "inside", (n, xy))

    def test_witnesses(self):
        for n, (a, b) in SHIFTS.items():
            result, trace = tree(n, a, b, 0, 18)
            self.assertEqual(result.verdict, "unstable")
            self.assertGreater(len(trace), 1)
            self.assertTrue(all(i.lo < x < i.hi for x, i in zip(result.witness, BOX, strict=True)))
            coeff = characteristic(pencil(n, a, b, 0)(*result.witness))
            self.assertEqual(point_test(coeff), "outside")
            self.assertNotEqual(coeff[-1], 0)
            h = schur_matrix(coeff)
            self.assertTrue(
                any(determinant([row[:k] for row in h[:k]]) < 0 for k in range(1, n + 1))
            )
            self.assertEqual(tree(n, a, b, 0, 4)[0], Result("unresolved"))
            control = tree(n, a, b, -4, 18)[0]
            self.assertEqual(control, Result("stable", MARGIN))
            p = characteristic(pencil(n, a, b, -4)(*result.witness))
            self.assertEqual(point_test(p, 1 - control.margin), "inside")

    def test_switching_counterexample(self):
        # Every frozen matrix is stable, but the two-step map expands (1,1).
        a, b = SHIFTS[2]
        self.assertEqual(tree(2, a, b, -4, 18)[0].verdict, "stable")
        matrix = pencil(2, a, b, -4)
        v = (1, 1)
        for offset in (Q(1, 8), -Q(1, 8)):
            x, y = Q(a, 512) + offset, Q(b, 512)
            self.assertTrue(all(i.lo < z < i.hi for i, z in zip(BOX, (x, y), strict=True)))
            v = tuple(sum(a * b for a, b in zip(row, v, strict=True)) for row in matrix(x, y))
        multiplier = -((Q(BASE[2] - 4, U) + Q(1, 8)) ** 2)
        self.assertEqual(v, (multiplier, multiplier))
        self.assertLess(multiplier, -1)

    def test_closed_box_and_equality(self):
        # k=1 and u=v=0 is marginal. Strictness matters at every depth.
        self.assertEqual(BASE[2] - 1, U)
        self.assertEqual(tree(2, 0, 0, -1, 10)[0], Result("unresolved"))
        self.assertEqual(tree(4, -80, 80, 0, 4)[0], Result("stable", MARGIN))
