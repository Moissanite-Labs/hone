"""Two-endpoint bounds for finite, reversible pairs of involutions. See GAP.md."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations, permutations


@dataclass(frozen=True)
class Walk:
    pairs: tuple  # two involutive permutations per block, loops retained
    g: Q  # common lower endpoint on each orbit's mean-zero space
    M: Q  # proposed upper endpoint
    s: Q  # sum of support projections = s P
    t: Q  # sum of squared blocks = t P + surplus vv^T
    surplus: Q = Q(0)
    v: tuple = ()


def cube():
    # Every nonzero vector and every pair sum occurs once around this cycle.
    steps = (1, 2, 4, 3, 6, 7, 5)
    actions = tuple(tuple(x ^ a for x in range(8)) for a in steps)
    return Walk(tuple(zip(actions, actions[1:] + actions[:1], strict=True)), 2, 4, 6, 48)


def symmetric(quotient=False):
    """Left action on permutations or on the image of a distinguished letter."""
    group = tuple(permutations(range(3)))
    swaps = tuple(a for a in group if sum(i == x for i, x in enumerate(a)) == 1)
    if quotient:
        return Walk(tuple(combinations(swaps, 2)), 1, 3, 3, 15)
    actions = tuple(tuple(group.index(tuple(a[i] for i in x)) for x in group) for a in swaps)
    sign = tuple(-1 if x in swaps else 1 for x in group)
    return Walk(tuple(combinations(actions, 2)), 1, 4, 3, 15, Q(33, 6), sign)


def _psd_rank(a):
    """Exact Schur complements, used only on a single orbit at a time."""
    rank = 0
    while a:
        d, *row = a[0]
        if d < 0 or (not d and any(row)):
            raise ValueError("invalid local spectral endpoint")
        a = [r[1:] for r in a[1:]]
        if d:
            rank += 1
            a = [
                [x - Q(u * v, d) for x, v in zip(r, row, strict=True)]
                for r, u in zip(a, row, strict=True)
            ]
    return rank


def _orbits(a, b, n):
    for p in (a, b):
        if sorted(p) != list(range(n)) or any(p[p[i]] != i for i in range(n)):
            raise ValueError("each generator must be an involutive permutation")
    unseen = set(range(n))
    while unseen:
        orbit = [unseen.pop()]
        for i in orbit:
            for j in (a[i], b[i]):
                if j in unseen:
                    unseen.remove(j)
                    orbit.append(j)
        yield orbit


def _cut_bound(pairs, n):
    """Small-graph control only. Every directed stub, including loops, has unit mass."""
    degree = 2 * len(pairs)
    h = Q(degree)
    for k in range(1, n // 2 + 1):
        for cut in combinations(range(n), k):
            out = sum(p[i] not in cut for pair in pairs for p in pair for i in cut)
            h = min(h, Q(out, k))
    return h * h / (2 * degree)


@dataclass(frozen=True)
class Bounds:
    weyl: Q
    cheeger: Q
    lower_only: Q
    upper_only: Q
    both: Q


def certify(w):
    """Verify the local intervals and both moment identities before using them."""
    if not w.pairs:
        raise ValueError("need at least one generator pair")
    n = len(w.pairs[0][0])
    if any(type(x) not in (int, Q) for x in (w.g, w.M, w.s, w.t, w.surplus, *w.v)):
        raise TypeError("only exact inputs")
    if not 0 < w.g <= w.M or w.surplus < 0 or n < 2:
        raise ValueError("invalid endpoints or surplus")
    v = w.v or (0,) * n
    if len(v) != n:
        raise ValueError("wrong residual dimension")

    support = [dict() for _ in range(n)]
    second = [dict() for _ in range(n)]
    weyl = 0
    for a, b in w.pairs:
        for orbit in _orbits(a, b, n):
            k = len(orbit)
            lower, upper = [], []
            for i in orbit:
                lo, hi = [], []
                for j in orbit:
                    p = (i == j) - Q(1, k)
                    # D = 2I - A - B, D² = 6I - 4(A+B) + AB + BA.
                    edges = (a[i] == j) + (b[i] == j)
                    d = 2 * (i == j) - edges
                    d2 = 6 * (i == j) - 4 * edges + (a[b[i]] == j) + (b[a[i]] == j)
                    support[i][j] = support[i].get(j, 0) + p
                    second[i][j] = second[i].get(j, 0) + d2
                    lo.append(d - w.g * p)
                    hi.append(w.M * p - d)
                lower.append(lo)
                upper.append(hi)
            rank = _psd_rank(lower)
            _psd_rank(upper)
            if k == n:
                if rank == n - 1:
                    raise ValueError("Weyl control requires an attained lower endpoint")
                weyl += w.g

    for i in range(n):
        for j in range(n):
            p = (i == j) - Q(1, n)
            if support[i].get(j, 0) != w.s * p:
                raise ValueError("false support identity")
            if second[i].get(j, 0) != w.t * p + w.surplus * v[i] * v[j]:
                raise ValueError("false second moment identity")
    both = Q(w.g * w.M * w.s + w.t, w.g + w.M)
    return Bounds(weyl, _cut_bound(w.pairs, n), w.g * w.s, Q(w.t, w.M), both)


def moments(w, x):
    """Independent action on a probe. Requires certified walk data for inference."""
    if len(x) != len(w.pairs[0][0]) or any(type(z) not in (int, Q) for z in x):
        raise ValueError("expected a rational vector on the vertices")
    S = m = T = Q(0)
    for a, b in w.pairs:
        for orbit in _orbits(a, b, len(x)):
            mean = Q(sum(x[i] for i in orbit), len(orbit))
            for i in orbit:
                y = 2 * x[i] - x[a[i]] - x[b[i]]
                S += (x[i] - mean) ** 2
                m += x[i] * y
                T += y**2
    return S, m, T


def endpoint_ratio(w, x):
    certify(w)
    S, m, T = moments(w, x)
    if w.M * S <= m:
        raise ValueError("saturated upper endpoint, no ratio")
    return (m * w.M - T) / (w.M * S - m)


if __name__ == "__main__":
    for name, walk in (("cube", cube()), ("regular", symmetric()), ("cosets", symmetric(True))):
        print(name, certify(walk))
