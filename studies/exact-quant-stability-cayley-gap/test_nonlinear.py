"""Rational fixed points, feedback hysteresis and loss of stability."""

import unittest
from fractions import Fraction as Q

import nonlinear as nl


def near(centre):
    return nl.Interval(centre - Q(1, 128), centre + Q(1, 128))


class Enclosures(unittest.TestCase):
    def test_interval_guards(self):
        band = nl.Interval(-3, 2)
        self.assertEqual(band.square(), nl.Interval(0, 9))
        self.assertEqual(band / nl.Interval(-3, -2), nl.Interval(-1, Q(3, 2)))
        with self.assertRaises(ZeroDivisionError):
            band / band
        with self.assertRaises(TypeError):
            nl.Interval(0, "1")
        with self.assertRaises(ValueError):
            nl.Interval(1, 0)
        for sign in (-1, 1):
            with self.assertRaises(ValueError):
                nl.inertia(near(sign))

    def test_exact_screen(self):
        self.assertIsNone(nl.screen(0, 1, 768))
        self.assertEqual(nl.screen(0, 72, 1536), (-Q(243, 128), Q(243, 128), True))
        self.assertEqual(nl.screen(384, 192, 768), (16, 496, False))
        # A Krawczyk image touching both endpoints is inconclusive.
        self.assertEqual(nl.screen(0, 48, 777), (-48, 48, False))
        self.assertIsNone(nl.screen(384, 4, 1600, -256))
        for m in (-1011, 293, 477):
            self.assertTrue(nl.screen(m, 4, 1600, -240)[2])
        with self.assertRaises(ValueError):
            nl.screen(0, 0, 0)

    def test_isolation_guards(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            nl.isolate([near(0), near(0)], 2)
        with self.assertRaisesRegex(ValueError, "unproved"):
            nl.isolate([nl.Interval(-2, 2)], 2)
        with self.assertRaisesRegex(ValueError, "separated"):
            nl.period_two(near(0), near(0), -2)
        with self.assertRaises(ValueError):
            nl.rounding_radius(-1)

    def test_repeller(self):
        (root,) = nl.isolate([near(0)], 2, leak=Q(3, 2))
        self.assertTrue(root.x.contains(0) and root.y.contains(0))
        self.assertEqual(root.inertia, (0, 2))


class Unfolding(unittest.TestCase):
    def test_both_folds(self):
        for sign in (-1, 1):
            g = nl.FOLD_GAIN
            x, h = Q(sign, 2), Q(-sign, 3)
            self.assertEqual(nl.gate(x, g, h), x)
            self.assertEqual(nl.slope(x, g), 1)
            with self.assertRaises(ZeroDivisionError):
                nl.fixed(near(x), g, h)
            with self.assertRaises(ValueError):
                nl.branches(h)
            # det d(R, R_x)/d(x,h) = -R_h R_xx at R_x=0.
            self.assertEqual((1 + x * x) * (6 * x - 2 * h), sign * Q(55, 12))
            (u, v), unique = nl.fold(near(x), near(h))
            self.assertTrue(unique and u.contains(x) and v.contains(h))

    def test_bistability_to_single_attractor(self):
        for sign in (-1, 1):
            h = sign * (Q(1, 4) + nl.rounding_radius(3))
            low, middle, high = nl.branches(h)
            self.assertLess(low.x.hi, middle.x.lo)
            self.assertLess(middle.x.hi, high.x.lo)
            self.assertEqual(low.inertia, (2, 0))
            self.assertEqual(middle.inertia, (1, 1))
            self.assertEqual(high.inertia, (2, 0))
            h = sign * (Q(1, 4) + nl.rounding_radius(2))
            (survivor,) = nl.branches(h)
            self.assertEqual(survivor.inertia, (2, 0))
            self.assertGreater((sign * survivor.x).lo, 0)

    def test_flip_obstruction_and_rescue(self):
        g = -Q(15, 16) - nl.rounding_radius(3)
        self.assertEqual(g, -1)
        self.assertEqual(nl.slope(0, g), -1)
        # At a flip only the period-two equation loses its simple root.
        self.assertTrue(nl.fixed(near(0), g)[1])
        with self.assertRaises(ZeroDivisionError):
            nl.krawczyk(
                (near(0),),
                lambda x: (nl.gate(nl.gate(x, g), g) - x,),
                lambda x: ((nl.slope(nl.gate(x, g), g) * nl.slope(x, g) - 1,),),
            )
        (u, v), unique = nl.flip(near(0), near(g))
        self.assertTrue(unique and u.contains(0) and v.contains(g))
        with self.assertRaises(ValueError):
            nl.contraction(g)

    def test_contraction_to_two_cycle(self):
        fine = -Q(15, 16) - nl.rounding_radius(4)
        self.assertEqual(nl.contraction(fine), Q(31, 32))
        self.assertEqual(nl.isolate([near(0)], fine)[0].inertia, (2, 0))
        coarse = -Q(15, 16) - nl.rounding_radius(2)
        self.assertEqual(nl.isolate([near(0)], coarse)[0].inertia, (1, 1))
        p = Q(1, 4)
        x, z, counts = nl.period_two(near(-p), near(p), coarse)
        self.assertTrue(x.contains(-p) and z.contains(p))
        for phase in (-p, p):
            y = -phase / 6
            self.assertEqual(nl.gate(phase, coarse), -phase)
            self.assertEqual(phase / 4 + y / 2, -y)
            self.assertEqual(nl.slope(phase, coarse), -Q(15, 17))
        self.assertEqual(counts, (2, 0))
