"""Build the independent, native-endian test vector stream and its answers."""

import sys
from collections import deque
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from struct import Struct

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elastic
import precision
from stability import Block, PEAK, RADIUS, require, strict_schur, switching

UNIT = 1 << 35
RECORD = Struct("=16h")
ANSWER = Struct("=2H4h")


def integer(x):
    require(x.denominator == 1, "non-integral scaling")
    return x.numerator


def clip(x):
    return min(32767, max(-32768, round(x)))


def affine(value, step, bits):
    zero = (1 << (bits - 1)) - 1
    return min(2 * zero + 1, max(0, zero + round(value / step)))


class Table:
    def __init__(self, inputs, answers):
        self.inputs = inputs
        self.answers = answers
        self.rows = self.lanes = 0
        self.flags = set()

    def emit(self, block, graph, coordinates, shrink, extra, state, probe=(0, 0, 0)):
        """Dense rational reference. The C path uses a rank-one integer MAC."""
        tokens, delay = graph.tokens, graph.delay
        b, d = block.bits, block.d
        x, y, n = coordinates
        den = UNIT * n*n
        t, u, v = block.factors(Q(x, n), Q(y, n), shrink)
        lam = t - sum(a * c for a, c in zip(u, v))
        stable = strict_schur(integer(den*t), integer(den*lam), den, d)
        require(stable == (max(abs(t), abs(lam)) < 1), "Schur recursion")
        flags = (stable + 2 * (max(abs(t), abs(lam)) <= RADIUS)
                 + 4 * (1 + block.excess - shrink <= RADIUS)
                 + 8 * (Q(tokens + extra, delay) >= 1))
        self.flags.add(flags)
        step = block.scale(shrink) * 32768
        whole, half, epsilon = probe
        bias = whole + Q(epsilon, den) + (half * step / 4 if abs(half) == 2 else Q(half, 2))
        raw = []
        for i, a in enumerate(u):
            value = sum(((t if i == j else 0) - a * c) * z
                        for j, (c, z) in enumerate(zip(v, state, strict=True)))
            raw.append(value + (bias if i == 0 else 0))
        codes = tuple(map(clip, raw))
        for i, (value, code) in enumerate(zip(raw, codes)):
            guard = (round(value) != code) + 2 * (value < 0) + 4 * (value > 0)
            flags |= guard << (4 + 3*i)
        quant = affine(raw[0], step, b)
        pad = (0,) * (4 - d)
        self.inputs.write(RECORD.pack(b, d, x, y, n, integer(shrink * UNIT),
                                      extra, tokens, delay, *state, *pad, *probe))
        self.answers.write(ANSWER.pack(flags, quant, *codes, *pad))
        self.rows += 1
        self.lanes += d
        return flags & 15, codes


def grid(table, block, graph):
    # One Q15 vector at each grid point, and the same vector after repair.
    # The box tests themselves are independent of the choice of state.
    inc = graph.extra
    points = 0
    for size in (16, 32, 64):
        n = size - 1
        for i, j in product(range(size), repeat=2):
            xy = 2*i - n, 2*j - n, n
            state = tuple(((i * 65535 // n + k * 17389 + j * 257) % 65536) - 32768
                          for k in range(block.d))
            before, _ = table.emit(block, graph, xy, 0, 0, state)
            after, _ = table.emit(block, graph, xy, block.repair, inc, state)
            require(before & 1 and not before & 12 and after == 15, "grid failure")
            points += 1
    require(points == 5376, "incomplete grid")


def boundaries(table, block, graph):
    d, b = block.d, block.bits
    inc = graph.extra
    delta = block.repair
    zero = (0,) * d
    centre, _ = table.emit(block, graph, (0, 0, 1), 0, 0, zero)
    require(centre & 1, "centre failed")
    peak = integer(8 * PEAK[d]), 0, 8
    for shrink, extra, expected in ((0, 0, 0), (0, inc, 8),
                                    (delta - Q(1, UNIT), inc, 9),
                                    (delta, inc - 1, 7), (delta, inc, 15)):
        actual, _ = table.emit(block, graph, peak, shrink, extra, zero)
        require(actual == expected, "joint boundary")
    # Both rails, cancellation, even and odd ties, both half-step signs.
    for whole, half, epsilon in product((-32768, -1, 0, 1, 32767), (-1, 0, 1), (-1, 0, 1)):
        table.emit(block, graph, (0, 0, 1), delta, inc, zero, (whole, half, epsilon))
    step = block.scale(delta) * 32768
    errors = [0, 0]
    for half, epsilon in product((-2, 2), (-1, 0, 1)):
        table.emit(block, graph, (0, 0, 1), delta, inc, zero, (0, half, epsilon))
        value = step * half / 4 + Q(epsilon, UNIT)
        for i, p in enumerate((24, 8)):
            errors[i] += precision.recalibrate(value, step, b, p) != affine(value, step, b)
    require(errors == [2, 2], "lost affine boundary")
    return errors


def rollout(table, graph):
    """Compare two schedules at equal issue count through the first recovery."""
    block = Block(4, 2)
    matrix = block.matrix(PEAK[2], 0, block.repair)
    count = elastic.TAGS + elastic.CONTEXTS
    seeds = [(1, 8)] + [(331*i, -487*i) for i in range(1, elastic.CONTEXTS)]

    def scheduled(extra):
        # The state FIFO contains (earliest read time, context, state).
        ready = deque((0, i, state) for i, state in enumerate(seeds))
        arcs = elastic.graph(graph.latency, extra)
        events = elastic.trace(arcs, count + 2 * graph.extra)
        reads, writes = events[elastic.READ], events[elastic.WRITE]
        pipeline = deque()
        issued = []
        for t in range(len(reads) - 1):
            if reads[t] < count and reads[t+1] > reads[t]:
                due, i, state = ready.popleft()
                require(t >= due and i == reads[t] % len(seeds), "stale context")
                flags, result = table.emit(block, graph, (1, 0, 2), block.repair,
                                           extra, state)
                require(flags == (15 if extra else 7), "issue certificate")
                pipeline.append((i, result))
                issued.append(result)
            if writes[t] < count and writes[t+1] > writes[t]:
                i, result = pipeline.popleft()
                ready.append((t + 1, i, result))
        require(len(issued) == count and len(ready) == len(seeds), "lost state")
        return issued

    issued = scheduled(graph.extra)
    require(issued == scheduled(0) and issued[1] != seeds[1], "writeback order")
    for p in (24, 8):
        state = seeds[0]
        for ref in issued[::elastic.CONTEXTS]:
            state = precision.step(matrix, state, (0, 0), p)
            require(ref == (1, 8) and state == (2, 8), "lost one-code drift")
    print(f"{count} issues per schedule, context 0 exact (1,8), binary32 and bfloat16 (2,8)")


def frontier(d, rows):
    # For fixed width, any larger damping or FIFO costs are dominated.
    # Derive the nondominated set and invert the damping budget for each row.
    keep = [p for p in rows if not any(q != p and all(a <= b for a, b in zip(q, p))
                                      for q in rows)]
    require(len(keep) == 3, "unexpected dominated design")
    for bits, delta, slots in keep:
        require(min(b for b, s, c in rows if s <= delta and c <= slots) == bits,
                "width budget")
    print(f"d={d} Pareto (bits, shrink, total slots)",
          " ".join(f"({b},{s},{c})" for b, s, c in keep))


def run(table):
    print("Alternating gates det(I-A^T A)", switching())
    print("Binary controls", precision.self_test())
    errors = [0, 0]
    for d in (2, 3, 4):
        designs = []
        for bits in (4, 6, 8):
            block = Block(bits, d)
            visits, box, _ = block.certify()
            graph = elastic.solve(bits, d)
            _, inc, total, m, delay, miss = graph
            grid(table, block, graph)
            mistakes = boundaries(table, block, graph)
            errors = [x + y for x, y in zip(errors, mistakes)]
            designs.append((bits, block.repair, total))
            print(f"d={d} b={bits} grid=5376 peak=({PEAK[d]},0) excess={block.excess}",
                  f"visits={visits} cell={','.join(map(str, box))} minor<0",
                  f"M/D={m}/{delay} first_miss={miss} add={inc}")
            if (d, bits) == (2, 4):
                rollout(table, graph)
        frontier(d, designs)
    require({0, 7, 8, 9, 15} <= table.flags, "missing negative controls")
    require((table.rows, table.lanes) == (105601, 308483), "table coverage")
    print("Affine boundary errors / 54 (binary32, bfloat16)", *errors)
    print(f"Replay requires exact equality on {table.rows} rows, {table.lanes} Q15 lanes")


if __name__ == "__main__":
    with open(sys.argv[1], "wb") as inputs, open(sys.argv[2], "wb") as answers:
        run(Table(inputs, answers))
