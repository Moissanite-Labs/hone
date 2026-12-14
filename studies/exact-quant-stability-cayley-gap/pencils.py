"""Affine feedback pencils and a rational oracle for the C tree traversal."""

from fractions import Fraction as Q

from schur import Interval, Result, characteristic, point_test

U = 1 << 21
BASE = {2: U + 1, 3: 2080704, 4: 7 * U // 8 + 1}
SHIFTS = {2: (41, -57), 3: (-49, 33), 4: (65, -33)}
BOX = (Interval(Q(-1, 4), Q(1, 4)),) * 2
MARGIN = Q(1, 8 * U)


def pencil(n, a, b, tweak):
    """x,y are errors in two tied coefficients. The feedback path closes at row 1."""
    k = Q(BASE[n] + tweak, U)

    def matrix(x, y):
        u, v = x - Q(a, 512), y - Q(b, 512)
        rows = [[0] * n for _ in range(n)]
        rows[0][:2] = [u, k + v]
        rows[1][:2] = [v - k, -u]
        if n > 2:
            rows[1][-1] = Q(1, 8 if n == 3 else 4)
            rows[2][0] = 1
            if n == 4:
                rows[3][2] = 1
        return rows

    return matrix


def tree(n, a, b, tweak, depth):
    """Return the coverage result and each box decision in depth-first order.

    The maximum of the reduced Jury score is attained by clamping the
    stationary point to the rectangle. Re-evaluate that point and the
    midpoint from the original matrix, including all feedback entries.
    """
    if any(type(x) is not int for x in (n, a, b, tweak, depth)):
        raise TypeError("screen inputs must be integers")
    if n not in BASE or max(abs(a), abs(b)) > 80 or abs(tweak) > 8192 or not 0 <= depth <= 32:
        raise ValueError("outside the proved screen domain")
    matrix = pencil(n, a, b, tweak)
    peak = (Q(a, 512), Q(b, 512) + {2: 0, 3: Q(BASE[n] + tweak, 63 * U), 4: Q(1, 8)}[n])

    def score(x, y):
        coeff = characteristic(matrix(x, y))
        d, c = coeff[2], coeff[-1]
        return (d, d + c * c, d - c)[n - 2]

    def encode(q):
        if q.denominator != 1:
            raise ArithmeticError("inexact wire value")
        return q.numerator

    trace = []
    pending = [(BOX, 0)]
    incomplete = False
    while pending:
        cell, level = pending.pop()
        mid = tuple(i.mid for i in cell)
        best = tuple(max(i.lo, min(i.hi, p)) for i, p in zip(cell, peak, strict=True))
        top, actual = score(*best), score(*mid)
        if top <= 1 - Q(1, U):
            tag = "cover"
        elif actual > 1:
            tag = "witness"
        elif level == depth:
            incomplete = True
            tag = "unknown"
        else:
            tag = "split"
            axis = level % 2
            i = cell[axis]
            for half in (Interval(i.mid, i.hi), Interval(i.lo, i.mid)):
                child = list(cell)
                child[axis] = half
                pending.append((tuple(child), level + 1))
        fields = [mid[0] * U, mid[1] * U, top * 4032 * U * U, actual * 4032 * U * U]
        trace.append(" ".join([tag, *(str(encode(q)) for q in fields)]))
        if tag == "witness":
            if point_test(characteristic(matrix(*mid))) != "outside":
                raise ArithmeticError("witness failed independent Schur test")
            return Result("unstable", witness=mid), trace
    if incomplete:
        return Result("unresolved"), trace
    return Result("stable", margin=MARGIN), trace
