"""Rational Schur tests and bounded subdivision for small real matrix pencils."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, permutations
from math import lcm, prod


def rational(x):
    if type(x) not in (int, Q):
        raise TypeError("expected int or Fraction")
    return Q(x)


@dataclass(frozen=True)
class Interval:
    lo: Q
    hi: Q

    def __post_init__(self):
        if rational(self.lo) > rational(self.hi):
            raise ValueError("reversed interval")

    @property
    def mid(self):
        return Q(self.lo + self.hi, 2)

    def __add__(self, other):
        other = enclose(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = enclose(other)
        values = [a * b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(values), max(values))

    __rmul__ = __mul__


def enclose(x):
    return x if isinstance(x, Interval) else Interval(x, x)


def determinant(a):
    """Leibniz expansion, also valid as an enclosure on intervals."""
    n = len(a)
    return sum(
        (-1) ** sum(x > y for x, y in combinations(p, 2)) * prod(a[i][j] for i, j in enumerate(p))
        for p in permutations(range(n))
    )


def characteristic(matrix):
    """Coefficients of det(zI-A), descending, via signed principal minors."""
    n = len(matrix)
    if not n or any(len(row) != n for row in matrix):
        raise ValueError("expected nonempty square matrix")
    for row in matrix:
        for entry in row:
            if not isinstance(entry, Interval):
                rational(entry)
    return [1] + [
        (-1) ** k
        * sum(
            determinant([[matrix[i][j] for j in s] for i in s]) for s in combinations(range(n), k)
        )
        for k in range(1, n + 1)
    ]


def schur_matrix(coeff):
    """Real Schur–Cohn form U U^T - V V^T, descending and reversed taps."""
    a = list(map(rational, coeff))
    n = len(a) - 1
    if n < 1 or not a[0]:
        raise ValueError("polynomial degree")
    return [
        [
            sum(a[i - k] * a[j - k] - a[n - i + k] * a[n - j + k] for k in range(min(i, j) + 1))
            for j in range(n)
        ]
        for i in range(n)
    ]


def reduce_degree(a):
    return [a[0] * a[i] - a[-1] * a[-1 - i] for i in range(len(a) - 1)]


def all_on_circle(a):
    """Resolve equal-modulus Schur pivots, including repeated reciprocal roots.

    A real polynomial with all roots on the circle is reciprocal up to sign.
    Under that symmetry the Newton sums s(k) equal s(-k), so the Toeplitz
    form with entries s(i-j) evaluates a test polynomial f by summing
    f(z) conjugate(f(1/conjugate(z))) over the roots z. Unit roots give
    squares. On any off-circle pair interpolate values 1 and -1 and set
    all other distinct values to zero. This gives a negative direction.
    """
    n = len(a) - 1
    if any(a[0] * a[i] != a[-1] * a[n - i] for i in range(n + 1)):
        return False
    powers = [Q(n)]
    for k in range(1, n):
        total = k * a[k] + sum(a[i] * powers[k - i] for i in range(1, k))
        powers.append(-Q(total, a[0]))
    h = [[powers[abs(i - j)] for j in range(n)] for i in range(n)]
    while h:
        d, *row = h[0]
        if d < 0 or (not d and any(row)):
            return False
        h = [r[1:] for r in h[1:]]
        if d:
            h = [
                [v - x * y / d for v, y in zip(r, row, strict=True)]
                for r, x in zip(h, row, strict=True)
            ]
    return True


def point_test(coeff, radius=1):
    """Return inside, outside (at least one strictly outside), or boundary."""
    r = rational(radius)
    if r <= 0 or len(coeff) < 2 or not coeff[0]:
        raise ValueError("need positive radius and nonconstant polynomial")
    a = [rational(c) * r**i for i, c in enumerate(reversed(coeff))][::-1]
    scale = lcm(*(x.denominator for x in a))
    a = [int(x * scale) for x in a]
    while len(a) > 1:
        if abs(a[0]) < abs(a[-1]):
            return "outside"
        if abs(a[0]) == abs(a[-1]):
            return "boundary" if all_on_circle(a) else "outside"
        a = reduce_degree(a)
    return "inside"


def box_inside(coeff, radius):
    a = [enclose(c) * rational(radius) ** i for i, c in enumerate(reversed(coeff))][::-1]
    while len(a) > 1:
        if a[0].lo <= max(abs(a[-1].lo), abs(a[-1].hi)):
            return False
        a = reduce_degree(a)
    return True


@dataclass(frozen=True)
class Result:
    verdict: str
    margin: Q | None = None
    witness: tuple | None = None


def certify(matrix, box, margin=None, depth=12):
    """The callback must enclose its matrix on interval inputs.

    With no requested margin, start at 1/2 and halve as needed. A strict
    interval proof at radius one persists for all sufficiently close radii.
    """
    automatic = margin is None
    margin = Q(1, 2) if automatic else rational(margin)
    if not 0 < margin < 1 or not box or type(depth) is not int or depth < 0:
        raise ValueError("bad margin, box or depth")
    if any(i.lo >= i.hi for i in box):
        raise ValueError("need a full-dimensional box")
    pending = [(tuple(box), depth)]
    unresolved = False
    while pending:
        cell, left = pending.pop()
        coeff = characteristic(matrix(*cell))
        if box_inside(coeff, 1 - margin):
            continue
        if automatic and box_inside(coeff, 1):
            while not box_inside(coeff, 1 - margin):
                margin /= 2
            continue
        mid = tuple(i.mid for i in cell)
        if point_test(characteristic(matrix(*mid))) == "outside":
            return Result("unstable", witness=mid)
        if left == 0:
            unresolved = True
            continue
        j = max(range(len(cell)), key=lambda i: cell[i].hi - cell[i].lo)
        x = cell[j]
        for half in (Interval(x.mid, x.hi), Interval(x.lo, x.mid)):
            pending.append((cell[:j] + (half,) + cell[j + 1 :], left - 1))
    return Result("unresolved") if unresolved else Result("stable", margin=margin)
