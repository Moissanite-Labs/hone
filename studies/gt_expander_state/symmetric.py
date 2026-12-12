"""Exact trace-exponential rounding of inverse-closed subsets in small groups.

Group elements are numbered in lexicographic order. The regular representation
need not be materialized. A symmetric integer convolution B of mass m satisfies

    tr_0(B**(2p)) = |G| sum_g (B**p)[g]**2 - m**(2p).

This computes both the conditional potentials and the independent walk checks.
"""

from hashlib import sha256
from itertools import permutations
from math import factorial


def gt_degree(q: int, d: int) -> int:
    """Taylor degree for exponential arguments of norm at most q."""
    if q < 0 or d <= 0:
        raise ValueError("invalid number of choices or representation dimension")
    return 6 * q + 4 + (2 * d - 1).bit_length()


def _psl27():
    # The generators x -> -1/x and x -> x+1 act on F_7 plus infinity (7).
    generators = ((7, 6, 3, 2, 5, 4, 1, 0), (1, 2, 3, 4, 5, 6, 0, 7))
    group = [tuple(range(8))]
    seen = set(group)
    for g in group:
        for h in generators:
            product = tuple(g[i] for i in h)
            if product not in seen:
                seen.add(product)
                group.append(product)
    if len(group) != 168:
        raise ArithmeticError("incorrect projective group order")
    return sorted(group)


def elements(name):
    """Enumerate any of S4, A5, S5, PSL27 or A6."""
    if name == "PSL27":
        return _psl27()
    if name not in ("S4", "A5", "S5", "A6"):
        raise ValueError("unsupported finite group")
    n = int(name[1])
    group = list(permutations(range(n)))
    if name.startswith("A"):
        group = [g for g in group if sum(x > y for i, x in enumerate(g)
                                         for y in g[i+1:]) % 2 == 0]
    return group


def multiplication(group):
    index = {g: i for i, g in enumerate(group)}
    return [[index[tuple(g[i] for i in h)] for h in group] for g in group]


def _moments(table, labels, count):
    """Yield (number of returns, trace off constants) for 2, 4, ... steps."""
    n = len(table)
    rows = [[row[i] for i in labels] for row in table]
    counts = [1] + [0] * (n - 1)
    for p in range(1, count + 1):
        lookup = counts.__getitem__
        counts = [sum(map(lookup, row)) for row in rows]
        returns = sum(v * v for v in counts)
        yield returns, n * returns - len(labels) ** (2 * p)


def walk_certificate(table, labels):
    """Require an exact upper bound 1/4 on every nonconstant absolute eigenvalue."""
    if not labels or any(g < 0 or g >= len(table) for g in labels):
        raise ValueError("invalid generator indices")
    if sorted(table[g].index(0) for g in labels) != sorted(labels):
        raise ValueError("need a nonempty inverse-closed multiset")
    for p, (returns, trace) in enumerate(_moments(table, labels, 64), 1):
        if 0 <= trace * 4 ** (2 * p) <= len(labels) ** (2 * p):
            return dict(generators=labels, steps=2*p, closed_walks=returns, trace=trace)
    raise ArithmeticError("walk count did not certify 1/4")


def _potential(table, labels, scale, degree):
    """Return the degree-D hyperbolic trace times D! scale**D at theta=1."""
    value = len(table) - 1
    for p, (_, trace) in enumerate(_moments(table, labels, degree // 2), 1):
        value = value * scale**2 * (2*p) * (2*p-1) + trace
    return 2 * value * (degree * scale if degree % 2 else 1)


def _partition(group, table, size, q):
    """Pair off involutions, then distribute inverse pairs deterministically."""
    n = len(table)
    inv = [row.index(0) for row in table]
    singles = [g for g in range(1, n) if g == inv[g]]
    forced = [0, singles.pop()]
    pairs = [(g, inv[g]) for g in range(1, n) if g < inv[g]]
    pairs.extend(zip(singles[::2], singles[1::2]))
    pairs.sort(key=lambda pair: sha256(bytes(group[pair[0]])).digest())
    # Each block contributes one half of its pairs to the complement.
    half = (n - size - len(forced)) // 2
    if not 1 <= q <= half or 2 * half > len(pairs) or size % 2:
        raise ValueError("invalid block sizes")
    blocks = []
    for i in range(q):
        width = half // q + (i < half % q)
        a = [x for _ in range(width) for x in pairs.pop()]
        b = [x for _ in range(width) for x in pairs.pop()]
        blocks.append((a, b))
    return forced, blocks


def _round(group, table, size, q):
    """Derandomize q independent fair choices between disjoint blocks.

    On the space orthogonal to constants the sum over G vanishes. Thus
    choosing S or its complement gives opposite matrices and equal potentials.
    B is twice the conditional mean of the omitted sum, divided by scale.
    Each block contributes L+R before rounding and 2L or 2R afterwards.
    The increment is ±(L-R)/scale, symmetric with norm at most one. The
    initial offset is deterministic. Every conditional mean has norm <= q
    by the mass bound, so we can use the same Taylor degree at every step.
    """
    n = len(table)
    forced, blocks = _partition(group, table, size, q)
    scale = 4 * ((n - size + 2*q - 1) // (2*q))
    degree = gt_degree(q, n - 1)
    denominator = factorial(degree) * scale**degree
    omitted = forced.copy()
    undecided = [x for pair in blocks for choice in pair for x in choice]
    previous = _potential(table, 2*omitted + undecided, scale, degree)
    signs = []
    for a, b in blocks:
        undecided = undecided[len(a) + len(b):]
        score, bit = min(
            (_potential(table, 2 * (omitted + choice) + undecided, scale, degree), i)
            for i, choice in enumerate((a, b))
        )
        # Golden-Thompson with v=(2|A|/scale)^2. An absolute Taylor
        # error of 1/2 at both steps costs at most (1+v)/2 + 1/2 <= 2.
        bound = previous * (scale**2 + 4 * len(a)**2)
        if 2 * len(a) > scale or (score - 2 * denominator) * scale**2 > bound:
            raise ArithmeticError("conditional trace envelope failed")
        signs.append(bit)
        omitted.extend((a, b)[bit])
        previous = score
    labels = sorted(set(range(n)) - set(omitted))
    if len(labels) != size or 0 in labels:
        raise ArithmeticError("incorrect generator set")
    result = walk_certificate(table, labels)
    result.update(order=n, q=q, scale=scale, degree=degree, choices=signs)
    return result, forced[1]


def make_symmetric():
    """Return JSON-ready certificates and the PSL byte transition table."""
    specs = (("S4", 18, 2), ("A5", 38, 4), ("S5", 70, 4), ("PSL27", 88, 4), ("A6", 256, 4))
    summary = {}
    for name, size, q in specs:
        group = elements(name)
        table = multiplication(group)
        result, involution = _round(group, table, size, q)
        summary[name] = result
        if name == "PSL27":
            # Include every nonidentity element once. Repeat the set plus
            # one excluded involution to attain the identity-free minimum.
            labels = list(range(1, len(group))) + result["generators"] + [involution]
            result["byte_map"] = walk_certificate(table, labels)
            psl_table = [[row[i] for i in labels] for row in table]
    return summary, psl_table
