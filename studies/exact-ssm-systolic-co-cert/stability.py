"""Exact frozen-box certificates for tied, quantised rank-one feedback."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, permutations, product

RADIUS = 1 - Q(1, 1 << 24)
CENTRE = Q(1, 4)
CLIP = Q(1, 1 << 16)
PEAK = {2: Q(1, 2), 3: -Q(5, 8), 4: Q(3, 8)}


def require(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def determinant(a):
    n = len(a)
    total = 0
    for cols in permutations(range(n)):
        term = 1
        for i, j in enumerate(cols):
            term *= a[i][j]
            if sum(k > j for k in cols[:i]) % 2:
                term = -term
        total += term
    return total


def schur_minor(matrix):
    """Full Schur–Cohn determinant, independently from the dense entries."""
    d = len(matrix)
    a = [1]
    for size in range(1, d + 1):
        minors = ([[matrix[i][j] for j in idx] for i in idx]
                  for idx in combinations(range(d), size))
        a.append((-1)**size * sum(map(determinant, minors)))
    return determinant([[sum(a[i-k] * a[j-k] - a[d-i+k] * a[d-j+k]
                             for k in range(min(i, j) + 1))
                         for j in range(d)] for i in range(d)])


def strict_schur(t, lam, den, d):
    """Integer Schur recursion on (den*z - t)^(d-1) (den*z - lam)."""
    a = [den, -lam]
    for _ in range(d - 1):
        a = [den * x - t * y for x, y in zip(a + [0], [0] + a)]
    while len(a) > 1:
        if abs(a[-1]) >= abs(a[0]):
            return False
        a = [a[0] * x - a[-1] * y for x, y in zip(a[:-1], reversed(a))]
    return True


def lift(x, y, d):
    return (x, y, x + y, x - y)[:d]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


@dataclass(frozen=True)
class Block:
    bits: int
    d: int

    def __post_init__(self):
        if self.bits not in (4, 6, 8) or self.d not in PEAK:
            raise ValueError("unsupported block")

    def offsets(self, x, y):
        return lift(Q(x, 1 << self.bits), y * CLIP, self.d)

    @property
    def peak(self):
        return self.offsets(PEAK[self.d], 0)

    @property
    def excess(self):
        return Q(1, 1 << (31 + self.bits // 2))

    @property
    def repair(self):
        return self.excess + 1 - RADIUS

    def scale(self, shrink):
        # Unsigned diagonal code 2^b-1, asymmetric zero point 2^(b-1)-1.
        intercept = 1 - self.d * CENTRE**2 - dot(self.peak, self.peak) + self.excess
        return (intercept - shrink) / (1 << (self.bits - 1))

    def factors(self, x, y, shrink=0):
        w = self.offsets(x, y)
        t = self.scale(shrink) * (1 << (self.bits - 1)) + 2 * dot(w, self.peak)
        return t, tuple(i + CENTRE for i in w), tuple(i - CENTRE for i in w)

    def matrix(self, x, y, shrink=0):
        t, u, v = self.factors(x, y, shrink)
        return tuple(tuple((t if i == j else 0) - a * b for j, b in enumerate(v))
                     for i, a in enumerate(u))

    def bounds(self, box, shrink):
        """Enclose t and lambda by affine extrema and squared distances."""
        xl, xh, yl, yh = box
        corners = [self.factors(x, y, shrink)
                   for x, y in product((xl, xh), (yl, yh))]
        ts = [t for t, _, _ in corners]
        low = high = 1 + self.excess - shrink
        for i, target in enumerate(self.peak):
            values = [u[i] - CENTRE - target for _, u, _ in corners]
            a, b = min(values), max(values)
            low -= max(a*a, b*b)
            if a*b > 0:
                high -= min(a*a, b*b)
        return min(ts), max(ts), low, high

    def isolate(self):
        # Subdivide the factored Schur determinant. The other factors have
        # fixed positive sign by the initial global bounds in certify().
        pending = [(-Q(1), Q(1), -Q(1), Q(1))]
        for visits in range(1, 257):
            box = pending.pop()
            _, _, low, high = self.bounds(box, 0)
            xl, xh, yl, yh = box
            if high <= 1:
                continue
            if low > 1 and max(map(abs, box)) < 1:
                x, y = (xl + xh) / 2, (yl + yh) / 2
                minor = schur_minor(self.matrix(x, y))
                require(minor < 0, "dense minor at isolated midpoint")
                return visits, box, minor
            if (xh - xl) * (1 << (16 - self.bits)) >= yh - yl:
                mid = (xl + xh) / 2
                children = [(xl, mid, yl, yh), (mid, xh, yl, yh)]
            else:
                mid = (yl + yh) / 2
                children = [(xl, xh, yl, mid), (xl, xh, mid, yh)]
            pending.extend(sorted(children, key=lambda b: self.bounds(b, 0)[-1]))
        raise ArithmeticError("subdivision budget exhausted")

    def check_codes(self):
        zero = (1 << (self.bits - 1)) - 1
        top = (1 << self.bits) - 1
        weight_step = Q(2, 1 << self.bits)
        for sign in (-1, 1):
            code = zero + sign * (1 << (self.bits - 3))
            require(0 <= code <= top and (code - zero) * weight_step == sign * CENTRE,
                    "weight code")
        require(CENTRE == Q(8192, 32768) and 2 * CLIP == Q(1, 32768), "Q15 gain")
        for delta in (0, self.repair):
            t, _, _ = self.factors(0, 0, delta)
            require((top - zero) * self.scale(delta) == t, "diagonal code")
            require((top - zero) * (self.scale(0) - self.scale(delta)) == delta,
                    "diagonal recalibration")
        # Grid abscissae have odd denominators <= 63, peaks divide 8.
        require((weight_step / (2 * 8 * 63))**2 > self.excess, "grid separation")

    def certify(self):
        self.check_codes()
        box = (-1, 1, -1, 1)
        lower, upper, low, high = self.bounds(box, 0)
        require(0 < lower <= upper < 1 and 0 < low and upper * high < 1,
                "unresolved Schur factors")
        require(high == 1 + self.excess and self.scale(self.repair) > 0,
                "incorrect maximum or recalibration")
        lower, upper, low, high = self.bounds(box, self.repair)
        require(0 < lower <= upper < RADIUS and 0 < low <= high == RADIUS,
                "closed-box repair")
        x = PEAK[self.d]
        for delta in (0, self.repair):
            t, u, v = self.factors(x, 0, delta)
            lam = t - dot(v, u)
            require(lam == 1 + self.excess - delta, "sharp lower bound")
            roots = [t] * (self.d - 1) + [lam]
            form = 1
            for a, b in product(roots, repeat=2):
                form *= 1 - a * b
            require(schur_minor(self.matrix(x, 0, delta)) == form and
                    (form < 0 if delta == 0 else form > 0), "peak Schur minor")
        require(schur_minor(self.matrix(0, 0)) > 0, "unstable centre")
        return self.isolate()


def switching():
    block = Block(4, 2)
    a = block.matrix(PEAK[2], 0, block.repair)
    cols = tuple(zip(*a))
    gram = tuple(tuple(dot(x, y) for y in cols) for x in cols)
    require(gram != tuple(tuple(dot(x, y) for y in a) for x in a), "normal gate")
    defect = determinant([[int(i == j) - gram[i][j] for j in range(2)]
                          for i in range(2)])
    require(defect < 0 and schur_minor(a) > 0 and schur_minor(cols) > 0,
            "lost switched instability")
    return defect
