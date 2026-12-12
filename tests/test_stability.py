"""Check the recurrences, matched nulls and decision rules on CPU."""

from unittest import TestCase

from studies.stability import NULL_LIMIT, depth, jerk, regime, shift_scores, track


class StabilityTests(TestCase):
    def test_implicit_jerk(self):
        noise = [0.1, -0.1, 0.2, -0.2, 0.0]
        states = [0.0] * 3
        for h, drive in zip(depth("d3", 2, 0.4, noise), noise, strict=True):
            c, b, a = states[-3:]
            jerk_term = h - 3 * a + 3 * b - c
            self.assertAlmostEqual(h + 0.25 * jerk_term, a + 0.4 * (1 - a) + drive)
            states.append(h)

    def test_matched_nyquist_gain(self):
        # The stationary response to (-1)^t is 1 / (2 - rate + gain).
        drive = [(-1) ** t for t in range(512)]
        for name in ("d1", "d2", "d3", "ema"):
            h = list(depth(name, 2, 0.25, drive))
            self.assertAlmostEqual((h[-2] - h[-1]) / 2, 1 / 3.75)
        result = jerk()
        self.assertEqual(result["verdict"], "OBSTRUCTION")
        for row in result["scores"].values():
            self.assertLess(row["d2"]["energy"], row["d3"]["energy"])
            self.assertLess(row["d3"]["energy"], row["raw"]["energy"])

    def test_slow_loop_boundaries(self):
        # A brief excursion cancels inside a block. A sustained one trips at t=8.
        data = [2, -2, 0, 0] + [10] * 7 + [11]
        actual = list(track("ashby", 1, data))
        self.assertEqual(actual[:7], list(track("ema", 1 / 16, data[:7])))
        self.assertEqual(actual[7:11], [10] * 4)
        self.assertEqual(actual[-1], 10 + 1 / 16)

    def test_recovery_and_null(self):
        cases = [(4, -10, [0] * 68)]
        instant = shift_scores("ema", 1, cases)
        self.assertEqual((instant["steps"], instant["null_rmse"]), (1, 0))
        frozen = shift_scores("ema", 0, cases)
        self.assertEqual((frozen["steps"], frozen["misses"]), (65, 1))
        result = regime()
        self.assertEqual(result["verdict"], "OBSTRUCTION")
        self.assertGreater(result["ratio"], 0.5)
        for row in result["scores"].values():
            self.assertLessEqual(row["null_rmse"], NULL_LIMIT)
            self.assertEqual(row["misses"], 0)
