"""A preloaded state loop with a slow return path for writeback tag credits."""

from fractions import Fraction as Q
from typing import NamedTuple


READ, NW, NE, SW, SE, CLIP, WRITE = range(7)
CONTEXTS = 64
TAGS = 4096


def graph(latency, extra=0, states=CONTEXTS):
    """Each arc is (source, target, initial tokens, transport delay)."""
    arcs = [(u, u, 1, 1) for u in range(7)]  # at most one issue per tick

    def fifo(u, v, delay, capacity, data=0, credit_delay=1):
        arcs.append((u, v, data, delay))
        arcs.append((v, u, capacity - data, credit_delay))

    fifo(READ, NW, 1, 2)
    for u, v in ((NW, NE), (NW, SW), (NE, SE), (SW, SE), (SE, CLIP)):
        fifo(u, v, latency, latency + 1)
    fifo(CLIP, WRITE, 1, 2)
    fifo(WRITE, READ, 1, CONTEXTS, states)
    fifo(READ, WRITE, 1, TAGS + extra, credit_delay=TAGS)
    return arcs


def karp_ratio(arcs):
    """Minimum M/D on a strongly connected graph with unit issue loops."""
    n = 1 + max(v for _, v, _, _ in arcs)

    def mean(rate):
        # Karp's minimum mean weight for q*M - p*D, with source 0.
        p, q = rate.as_integer_ratio()
        weights = [(u, v, q * m - p * d) for u, v, m, d in arcs]
        dist = [[0] + [None] * (n - 1)]
        for _ in range(n):
            row = [None] * n
            for u, v, w in weights:
                prev = dist[-1][u]
                if prev is not None and (row[v] is None or prev + w < row[v]):
                    row[v] = prev + w
            dist.append(row)
        return min(
            max(Q(dist[n][v] - row[v], n - k)
                for k, row in enumerate(dist[:-1]) if row[v] is not None)
            for v in range(n)
        )

    # Every simple cycle visits each source at most once. Distinct ratios
    # with denominator <= bound are separated by at least 1/bound**2.
    bound = sum(max(d for u, _, _, d in arcs if u == i) for i in range(n))
    lo, hi = Q(0), Q(1)
    while (hi - lo) * bound**2 >= 1:
        mid = (lo + hi) / 2
        if mean(mid) < 0:
            hi = mid
        else:
            lo = mid
    ratio = ((hi + lo) / 2).limit_denominator(bound)
    if mean(ratio) != 0:
        raise ArithmeticError("unresolved cycle ratio")
    return ratio


def cycles(arcs):
    """Independent enumeration. Start at each circuit's least vertex."""
    def visit(path, edges):
        for arc in arcs:
            u, v, _, _ = arc
            if u == path[-1]:
                if v == path[0]:
                    yield edges + [arc]
                elif v > path[0] and v not in path:
                    yield from visit(path + [v], edges + [arc])

    for start in sorted({u for u, _, _, _ in arcs}):
        yield from visit([start], [])


def audit(arcs):
    totals = [(sum(e[2] for e in cycle), sum(e[3] for e in cycle))
              for cycle in cycles(arcs)]
    critical = min(totals, key=lambda pair: Q(*pair))
    if Q(*critical) != karp_ratio(arcs):
        raise ArithmeticError("Karp and circuit enumeration disagree")
    return critical


def trace(arcs, ticks):
    """history[v][t] counts firings of v strictly before tick t."""
    history = [[] for _ in range(7)]
    inputs = [[] for _ in history]
    for u, v, m, d in arcs:
        inputs[v].append((history[u], m, d))
    for counts in history:
        counts.append(0)
    for t in range(ticks):
        for counts, incoming in zip(history, inputs):
            # All delays are positive, so every lookup precedes this tick.
            fired = counts[t]
            for source, m, d in incoming:
                if fired >= m + (source[t + 1 - d] if t >= d else 0):
                    break
            else:
                fired += 1
            counts.append(fired)
    return history


def check_trace(arcs, latency, gap):
    # Check two whole periods and the recovery from the second possible gap.
    period = TAGS + gap
    fill = 2 + 3 * latency
    history = trace(arcs, 2 * period + fill + 1)
    reads = history[READ]
    for t, count in enumerate(reads):
        periods, phase = divmod(t, period)
        if count != periods * TAGS + min(phase, TAGS):
            raise ArithmeticError(f"unexpected read count at tick {t}")
    # Each write must consume the matching state tag and both PE branches.
    offsets = (0, 1, 1 + latency, 1 + latency, 1 + 2 * latency, fill - 1, fill)
    for counts, offset in zip(history, offsets):
        if counts[offset:] != reads[:len(reads) - offset]:
            raise ArithmeticError("misaligned wavefront")
    return next((t for t, count in enumerate(reads[1:]) if count != t + 1), None)


class Certificate(NamedTuple):
    latency: int
    extra: int
    total: int
    tokens: int
    delay: int
    miss: int


def solve(bits, d):
    """Solve for the least tag capacity at fixed preload and PE latency."""
    if bits not in (4, 6, 8) or d not in (2, 3, 4):
        raise ValueError("unsupported PE layout")
    latency = d * (bits // 2)
    fill = 2 + 3 * latency
    base = graph(latency)
    m, delay = audit(base)
    miss = check_trace(base, latency, fill)
    if (m, delay, miss) != (TAGS, TAGS + fill, TAGS):
        raise ArithmeticError("missing long-horizon deficit")

    # A simple circuit uses the tag credit arc at most once. The binding
    # circuit therefore needs at least D-M extra tokens. Check sufficiency.
    extra = delay - m
    repaired = graph(latency, extra)
    short = audit(graph(latency, extra - 1))
    if Q(*short) != Q(delay - 1, delay) or Q(*audit(repaired)) != 1:
        raise ArithmeticError("nonminimal tag FIFO repair")
    if check_trace(repaired, latency, 0) is not None:
        raise ArithmeticError("repaired loop missed an issue")
    # A tag repair cannot cover a shortage of independent recurrent states.
    if Q(*audit(graph(latency, extra, states=fill))) != Q(fill, fill + 1):
        raise ArithmeticError("undetected state starvation")
    slots = sum(tokens for u, v, tokens, _ in repaired if u != v)
    if slots != 4171 + 8 * latency:
        raise ArithmeticError("FIFO accounting")
    return Certificate(latency, extra, slots, m, delay, miss)
