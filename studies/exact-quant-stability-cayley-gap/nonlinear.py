"""Exact enclosures for a rational feedback gate and a leaky memory tap.

In sum and difference coordinates x,y the update is (F(x), x/4 + a*y).
Thus back substitution gives every fixed point and the characteristic
polynomial factors into two real linear terms. All denominators cleared
from the fixed and multiplier equations are powers of 1+x² > 0.
"""

from dataclasses import dataclass
from fractions import Fraction as Q


def _q(value):
    if type(value) not in (int, Q):
        raise TypeError("expected an integer or Fraction")
    return Q(value)


@dataclass(frozen=True)
class Interval:
    lo: Q
    hi: Q

    def __post_init__(self):
        object.__setattr__(self, "lo", _q(self.lo))
        object.__setattr__(self, "hi", _q(self.hi))
        if self.lo > self.hi:
            raise ValueError("reversed interval")

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __add__(self, other):
        other = _interval(other)
        return Interval(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __mul__(self, other):
        other = _interval(other)
        products = [x * y for x in (self.lo, self.hi) for y in (other.lo, other.hi)]
        return Interval(min(products), max(products))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = _interval(other)
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("pole in enclosure")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def square(self):
        low = 0 if self.lo <= 0 <= self.hi else min(self.lo**2, self.hi**2)
        return Interval(low, max(self.lo**2, self.hi**2))

    def contains(self, value):
        return self.lo <= _q(value) <= self.hi


def _interval(value):
    return value if isinstance(value, Interval) else Interval(value, value)


def _square(x):
    return x.square() if isinstance(x, Interval) else _q(x) ** 2


def _inverse(matrix):
    """Only one- and two-variable systems are used below."""
    if len(matrix) == 1:
        return ((1 / _q(matrix[0][0]),),)
    (a, b), (c, d) = matrix
    scale = 1 / _q(a * d - b * c)
    return ((scale * d, -scale * b), (-scale * c, scale * a))


def krawczyk(box, residual, jacobian):
    """Return (image, strict inclusion) for a differentiable residual.

    The Jacobian must enclose every derivative on the box. With Y the exact
    midpoint inverse, K = m - Y f(m) + (I - Y J(box))(box - m). Inclusion
    in the open box gives a self-map. Each image radius is a sum of
    absolute row bounds times input radii, so strict inclusion also gives
    a contraction in the sup norm weighted by the input radii.
    """
    mid = tuple((b.lo + b.hi) / 2 for b in box)
    inverse = _inverse(jacobian(*mid))
    values = residual(*mid)
    columns = tuple(zip(*jacobian(*box), strict=True))
    if len(columns) != len(box):
        raise ValueError("Jacobian dimension mismatch")

    def dot(row, col):
        return sum(a * b for a, b in zip(row, col, strict=True))

    image = []
    for i, row in enumerate(inverse):
        centre = mid[i] - dot(row, values)
        correction = sum(
            (int(i == j) - dot(row, col)) * (box[j] - mid[j]) for j, col in enumerate(columns)
        )
        image.append(centre + correction)
    unique = all(b.lo < k.lo and k.hi < b.hi for b, k in zip(box, image, strict=True))
    return tuple(image), unique


def gate(x, gain, bias=0):
    if not isinstance(x, Interval):
        x = _q(x)
    return _q(gain) * x / (1 + _square(x)) + _q(bias)


def slope(x, gain):
    z = _square(x)
    return _q(gain) * (1 - z) / _square(1 + z)


def contraction(gain, leak=Q(1, 2)):
    """Global sup-norm bound, since |1-x²| <= 1+x² <= (1+x²)²."""
    bound = max(abs(_q(gain)), Q(1, 4) + abs(_q(leak)))
    if bound >= 1:
        raise ValueError("no strict contraction from this bound")
    return bound


def _residual(x, g, h):
    return (1 + _square(x)) * (x - h) - g * x


def _dx(x, g, h):
    return 3 * _square(x) - 2 * h * x + 1 - g


def fixed(box, gain, bias=0):
    g, h = _q(gain), _q(bias)
    image, unique = krawczyk((box,), lambda x: (_residual(x, g, h),), lambda x: ((_dx(x, g, h),),))
    return image[0], unique


def screen(m, r, g, h=0):
    """C comparison in units of 1/768. A singular midpoint has no image."""
    if r <= 0:
        raise ValueError("positive radius required")
    try:
        image, unique = fixed(Interval(Q(m - r, 768), Q(m + r, 768)), Q(g, 768), Q(h, 768))
    except ZeroDivisionError:
        return None
    return 768 * image.lo, 768 * image.hi, unique


def inertia(*multipliers):
    """Schur counts (inside, outside) with a strict unit-circle guard."""
    inside = outside = 0
    for value in multipliers:
        band = _interval(value)
        if -1 < band.lo and band.hi < 1:
            inside += 1
        elif band.hi < -1 or 1 < band.lo:
            outside += 1
        else:
            raise ValueError("unresolved multiplier")
    return inside, outside


@dataclass(frozen=True)
class State:
    x: Interval
    y: Interval
    inertia: tuple


def isolate(boxes, gain, bias=0, leak=Q(1, 2)):
    """Check proposed scalar windows, lift through the tap, reject duplicates."""
    a = _q(leak)
    states = []
    for box in boxes:
        x, unique = fixed(box, gain, bias)
        if not unique:
            raise ValueError("fixed point unproved")
        if any(x.lo <= s.x.hi and s.x.lo <= x.hi for s in states):
            raise ValueError("overlapping enclosures")
        y = x / (4 * (1 - a))
        states.append(State(x, y, inertia(slope(x, gain), a)))
    return states


def rounding_radius(bits):
    """A zero-centred auxiliary coefficient with this many fractional bits."""
    if type(bits) is not int or bits < 0:
        raise ValueError("invalid precision")
    return Q(1, 2 ** (bits + 1))


FOLD_GAIN = Q(25, 12)


def branches(bias):
    """Exhaust all roots on success. Close to a fold the budget can fail.

    For H(x) = x - g*x/(1+x²), H'(x) has numerator
    (x² - 1/4)(x² + 13/3). H(-1/2)=1/3 and H(1/2)=-1/3.
    The three pieces are strictly monotone and H(±3) is beyond ±1.
    """
    h = _q(bias)
    if abs(h) > 1 or abs(h) == Q(1, 3):
        raise ValueError("outside range or at a fold")
    knots = (Q(-3), Q(-1, 2), Q(1, 2), Q(3))
    boxes = []

    def value(x):
        return _residual(x, FOLD_GAIN, h)

    for left, right in zip(knots, knots[1:], strict=False):
        if value(left) * value(right) > 0:
            continue
        # A wider window than the final bracket keeps exact roots interior.
        for _ in range(16):
            mid = (left + right) / 2
            if value(left) * value(mid) <= 0:
                right = mid
            else:
                left = mid
        boxes.append(Interval(2 * left - right, 2 * right - left))
    return isolate(boxes, FOLD_GAIN, h)


def fold(x_box, bias_box):
    """Augment the fixed residual by its x derivative at fixed gain."""
    g = FOLD_GAIN
    return krawczyk(
        (x_box, bias_box),
        lambda x, h: (_residual(x, g, h), _dx(x, g, h)),
        lambda x, h: (
            (_dx(x, g, h), -1 - _square(x)),
            (6 * x - 2 * h, -2 * x),
        ),
    )


def flip(x_box, gain_box):
    """Augment by the numerator of 1 + F'(x) at zero bias."""
    return krawczyk(
        (x_box, gain_box),
        lambda x, g: (_residual(x, g, 0), (1 + x * x) ** 2 + g * (1 - x * x)),
        lambda x, g: (
            (_dx(x, g, 0), -x),
            (4 * x * (1 + _square(x)) - 2 * g * x, 1 - _square(x)),
        ),
    )


def period_two(left, right, gain):
    """Isolate a genuine two-cycle at leak a=1/2 and classify its derivative.

    At g=-1 the odd gate is -x+x³-x⁵/(1+x²), with multiplier derivative
    one in g. For g<-1 the exact pair ±sqrt(-1-g) also follows by solving
    F(x)=-x. The memory tap at either phase x is y=-x/(4*(1+a)).
    """
    if left.hi >= right.lo:
        raise ValueError("phases must be separated")
    g = _q(gain)
    (x, z), unique = krawczyk(
        (left, right),
        lambda x, z: (gate(x, g) - z, gate(z, g) - x),
        lambda x, z: ((slope(x, g), -1), (-1, slope(z, g))),
    )
    if not unique:
        raise ValueError("cycle unproved")
    return x, z, inertia(slope(x, g) * slope(z, g), Q(1, 4))
