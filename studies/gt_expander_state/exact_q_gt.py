"""Deterministic Cayley alphabets and integer certificates. Standard library only."""

import argparse
from array import array
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import comb, factorial
from operator import mul
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
if __package__:
    from .symmetric import gt_degree, make_symmetric
else:
    sys.path.insert(0, str(ROOT))
    from symmetric import gt_degree, make_symmetric

ALPHABET = 256
ROUNDS = 8


def compose(left, right):
    """Permutation images, first right then left."""
    return bytes(left[i] for i in right)


def inverse(g):
    return bytes(map(g.index, range(len(g))))


def rank_even(g):
    """Each adjacent pair of lexicographic ranks has one even permutation."""
    pool = list(range(len(g)))
    rank = parity = 0
    for x in g:
        digit = pool.index(x)
        rank = rank * len(pool) + digit
        parity ^= digit & 1
        pool.pop(digit)
    if parity:
        raise ValueError("odd permutation")
    return rank // 2


def unrank_even(n, index):
    if n < 2 or not 0 <= index < factorial(n) // 2:
        raise ValueError("index outside the alternating group")
    pool = list(range(n))
    out = bytearray()
    parity = 0
    while len(pool) > 2:
        digit, index = divmod(index, factorial(len(pool) - 1) // 2)
        out.append(pool.pop(digit))
        parity ^= digit & 1
    if parity:
        pool.reverse()
    return bytes(out + bytes(pool))


def cycle_candidates(n):
    """Visit distinct prime-order subgroups in a reproducible order."""
    if n not in (8, 12):
        raise ValueError("expected degree 8 or 12")
    seen = set()
    counter = 0
    while len(seen) < 2 * ALPHABET:
        # Discard tied keys instead of giving the low points priority.
        keys = sha256(counter.to_bytes(8, "big")).digest()
        counter += 1
        keys = [keys[2*i:2*i+2] for i in range(n)]
        if len(set(keys)) != n:
            continue
        orbit = sorted(range(n), key=keys.__getitem__)[:-1]
        image = bytearray(range(n))
        for x, y in zip(orbit, orbit[1:] + orbit[:1]):
            image[x] = y
        g = bytes(image)
        powers = [g]
        for _ in range(n - 3):
            powers.append(compose(g, powers[-1]))
        key = min(powers)
        if key not in seen:
            seen.add(key)
            yield g


def action(block, exterior):
    """Sum of point matrices, or their signed action on pairs (exterior square)."""
    n = len(block[0])
    pairs = list(combinations(range(n), 2))
    index = {pair: i for i, pair in enumerate(pairs)}
    size = len(pairs) if exterior else n
    matrix = [[0] * size for _ in range(size)]
    for g in block:
        if exterior:
            for i, (x, y) in enumerate(pairs):
                a, b = g[x], g[y]
                if a < b:
                    matrix[index[a, b]][i] += 1
                else:
                    matrix[index[b, a]][i] -= 1
        else:
            for i, j in enumerate(g):
                matrix[j][i] += 1
    return matrix


def combine(a, b, sign):
    return [[x + sign*y for x, y in zip(row, other)] for row, other in zip(a, b)]


def gram(matrix):
    return [[sum(map(mul, x, y)) for y in matrix] for x in matrix]


def even_traces(matrix, count):
    """tr((U U*)^j) for j = 0..count. All powers of the Gram matrix are symmetric."""
    yield len(matrix)
    base = gram(matrix)
    power = base
    for j in range(1, count + 1):
        yield sum(row[i] for i, row in enumerate(power))
        if j < count:
            power = [[sum(map(mul, x, y)) for y in base] for x in power]


def dilation_score(matrix, degree, scale):
    """D! scale^D times the truncated two-sided potential at theta=1.

    The dilation of U/scale has zero odd traces. Even traces are twice
    the Gram traces and the two signs of the exponential agree.
    """
    weight = factorial(degree) * scale**degree
    total = 0
    for j, trace in enumerate(even_traces(matrix, degree // 2)):
        if j:
            weight //= scale**2 * (2*j - 1) * (2*j)
        total += 4 * trace * weight
    return total


def directed(n):
    # One fair sign per pair of disjoint blocks. Each signed half-difference
    # of block averages has norm <= 1. Rounding controls the deviation from
    # the pool mean. The final certificates concern the selected set itself.
    pool = list(cycle_candidates(n))
    width = ALPHABET // ROUNDS
    actions = (False, True) if n == 8 else (False,)
    dimension = 2 * sum(n*(n-1)//2 if ext else n for ext in actions)
    degree = gt_degree(ROUNDS, dimension)
    denominator = factorial(degree) * (2*width)**degree
    previous = 2 * dimension * denominator
    chosen = []
    signs = []
    running = []
    for start in range(0, len(pool), 2*width):
        a = pool[start:start+width]
        b = pool[start+width:start+2*width]
        delta = [combine(action(a, ext), action(b, ext), -1) for ext in actions]
        if not running:
            running = [combine(m, m, -1) for m in delta]
        options = []
        for sign in (1, -1):
            trial = [combine(s, m, sign) for s, m in zip(running, delta)]
            score = sum(dilation_score(m, degree, 2*width) for m in trial)
            options.append((score, sign, trial))
        score, sign, running = min(options)
        # Variance <= 1. Allow for truncation at both ends of the step.
        if score > 2 * previous + 2 * denominator:
            raise ArithmeticError("dilation trace envelope failed")
        previous = score
        signs.append(sign)
        chosen.extend(a if sign == 1 else b)
    if len(set(chosen)) != ALPHABET or any(
        compose(x, y) == compose(y, x) for x, y in combinations(chosen, 2)
    ):
        raise ArithmeticError("duplicate or commuting pair")
    return chosen, dict(rounds=ROUNDS, block_size=width, signs=signs,
                        dimension=dimension, degree=degree, theta=1)


def walk_bound(order, closed, steps, size=ALPHABET):
    """Subtract the trivial representation before bounding the largest term."""
    mass = size**steps
    trace = order * closed - mass
    if trace < 0 or (4**steps) * trace > mass:
        raise ArithmeticError("quarter singular-value bound failed")
    return dict(steps=steps, closed=closed, nontrivial_trace=trace,
                denominator=mass, sigma_upper="1/4")


def regular_certificate(generators, p=6):
    """Meet the two halves of a length-2p walk on the bipartite dilation.

    Index the full A8, not just a few representations. Use translations by
    the generators as sparse permutations, never form a dense Gram matrix.
    """
    n = len(generators[0])
    if n != 8 or p < 1:
        raise ValueError("the enumerated walk requires A8 and positive p")
    elements = [unrank_even(n, i) for i in range(factorial(n)//2)]
    index = {g: i for i, g in enumerate(elements)}
    moves = []
    for g in generators:
        table = bytes.maketrans(bytes(range(n)), g)
        moves.append(array("H", (index[h.translate(table)] for h in elements)))
    counts = [1] + [0] * (len(elements) - 1)
    for step in range(p):
        dest = [0] * len(elements)
        for move in moves:
            if step % 2:
                for i, j in enumerate(move):
                    dest[j] += counts[i]
            else:
                for i, j in enumerate(move):
                    dest[i] += counts[j]
        counts = dest
    if sum(counts) != len(generators)**p:
        raise ArithmeticError("walk lost mass")
    return walk_bound(len(elements), sum(x*x for x in counts), 2*p, len(generators))


def point_certificate(generators, p=4):
    traces = list(even_traces(action(generators, False), p))
    return walk_bound(1, traces[-1], 2*p, len(generators))


def triple_certificate(generators):
    """Compare the A12 Gram walk with uniform three-cycles.

    For each triple find a distinct generator difference h with h^r a
    three-cycle on that support. The reversed pair gives the inverse.
    Squared displacement under h^r costs at most r^2 times that under h.
    See README for the comparison with the uniform measure on A12.
    """
    powers = {}
    for a, b in combinations(generators, 2):
        h = compose(inverse(a), b)
        power = h
        for r in range(1, 5):
            support = tuple(i for i, x in enumerate(power) if i != x)
            if len(support) == 3:
                powers[support] = min(r, powers.get(support, r))
                break
            power = compose(h, power)
    if len(powers) != comb(12, 3):
        raise ArithmeticError("incomplete three-cycle cover")
    maximum = max(powers.values())
    gap = Fraction(2 * len(powers), (10 * maximum * len(generators))**2)
    return dict(triples=len(powers), max_power=maximum, gram_gap_lower=str(gap))


def differential_count(images, mask):
    """Count all colliding three-byte windows with distinct first two bytes.

    For XYZ = X'Y'Z', match Y'^-1 X'^-1 X Y against Z' Z^-1.
    No sampling or conditioning on whether the chosen register wins.
    """
    a, b, c = mask
    inv = list(map(inverse, images))
    right = Counter(compose(images[z ^ c], inv[z]) for z in range(len(images)))
    hits = 0
    for x in range(len(images)):
        middle = compose(inv[x ^ a], images[x])
        for y in range(len(images)):
            if x != y:
                hits += right[compose(inv[y ^ b], compose(middle, images[y]))]
    return hits


def make_directed(n):
    generators, rounding = directed(n)
    info = dict(order=factorial(n)//2, generators=list(map(list, generators)),
                rounding=rounding, point_action=point_certificate(generators))
    if n == 8:
        info["regular"] = regular_certificate(generators)
        info["retrieval_triples"] = dict(
            total=256 * 255 * 256,
            crc16=differential_count(generators, (1, 16, 33)),
            fnv16=differential_count(generators, (128, 0, 128)),
        )
    else:
        info["regular"] = triple_certificate(generators)
    return info


def render_header(psl, a8, a12):
    lines = [
        "/* Generated by exact_q_gt.py. Do not edit by hand. */",
        "#ifndef HONE_GT_TABLES_H", "#define HONE_GT_TABLES_H",
        "#include <stdint.h>", "",
    ]
    for name, table in (("psl", psl), ("a8", a8), ("a12", a12)):
        lines.append(f"static const uint8_t gt_{name}[{len(table)}][{len(table[0])}] = {{")
        for row in table:
            lines.append("    {" + ",".join(map(str, row)) + "},")
        lines.extend(["};", ""])
    return "\n".join(lines + ["#endif", ""])


def artifacts():
    summary, psl = make_symmetric()
    summary["a8"] = make_directed(8)
    summary["a12"] = make_directed(12)
    header = render_header(psl, summary["a8"]["generators"], summary["a12"]["generators"])
    # Keep individual permutations on one line for reviewing table changes.
    pretty = json.dumps(summary, sort_keys=True, indent=2)
    pretty = re.sub(r"\[\s*-?\d+(?:,\s*-?\d+)*\s*\]",
                    lambda m: json.dumps(json.loads(m[0])), pretty)
    return {"tables.h": header, "cert_summary.json": pretty + "\n"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify committed files in place")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    for name, contents in artifacts().items():
        path = args.output / name
        data = contents.encode("ascii")
        if args.check:
            if path.read_bytes() != data:
                raise SystemExit(f"stale generated file {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".tmp")
            temp.write_bytes(data)
            temp.replace(path)
        print(sha256(data).hexdigest(), name)


if __name__ == "__main__":
    main()
