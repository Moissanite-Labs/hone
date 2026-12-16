"""Exact reference. --inputs emits only the integer challenges for the C replay."""
import json
import sys
from fractions import Fraction as Q
from typing import NamedTuple


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


class Case(NamedTuple):
    width: int
    steps: int
    k0: int
    k1: int
    twice_alpha: int
    gap: int
    radius: int
    gated: int
    weak: int
    strong: int
    ridge: int
    hw: int
    hs: int
    corner: int
    seen: int
    lost: int
    capacity_num: int
    amplitude: int


# Number of experts, slots, tasks and binade exponent.
CONFIG = (256, 8, 64, 54)
# Projector direction, residual mix, independent-key example, filters and score offsets.
FIXTURE = (1, 1, 3, 1, 0, 1, 1, 0, 1, 1, 1, -1, -1, 2, -1, -1, 0, 3, 1, 2,
           1, -1, 0, 1, -1, 0, 11, 16, 1, 1)
BASE = Case(128, 196, 1, -1, 2, 6, 1, 1, 1, 10000, 100, 101, 10100, 1,
            3, 1, 3, 1024)


def challenges():
    yield BASE, "ok"
    for i in range(12):
        c = BASE._replace(width=i+2, steps=i+4, amplitude=64+i, gap=6+2*i,
                          seen=i+2, lost=i+1, capacity_num=i+2)
        yield c, "ok"
        yield c._replace(steps=c.width-1), "rank"
        yield c._replace(k1=0), "key"
        yield c._replace(twice_alpha=1), "decay"
        yield c._replace(radius=c.gap//2), "tie"
        yield c._replace(gated=0), "bypass"
        yield c._replace(hw=c.hs, hs=c.hw), "spectrum"
        yield c._replace(corner=i+2), "box"
        yield c._replace(capacity_num=c.seen-1), "capacity"


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def project(row, p):
    return tuple(dot(row, col) for col in zip(*p, strict=True))


def step(row, key, value, alpha=1):
    error = Q(value-dot(row, key), dot(key, key))
    return tuple(alpha*x+error*k for x, k in zip(row, key, strict=True))


def sweep(c):
    # Sparse axis keys. Track every diagonal entry of the homogeneous product.
    row = list(range(1, c.width+1))
    residual = [1]*c.width
    target = [-x for x in row]
    for t in range(c.steps):
        j = t % c.width
        k = (t % 3 + 1,)
        row[j], = step((row[j],), k, k[0]*target[j])
        residual[j], = step((residual[j],), k, 0)
    error = [a-b for a, b in zip(row, target, strict=True)]
    return dot(residual, residual), dot(error, error)


def protected(c):
    axis = FIXTURE[:2]
    p = tuple(tuple(Q(x*y, dot(axis, axis)) for y in axis) for x in axis)
    require(tuple(project(r, p) for r in p) == p and tuple(zip(*p)) == p, "projector")
    row = (c.gap+1, c.gap-1)
    initial = project(row, p)
    for t in range(c.steps):
        key = (c.k0, c.k1)
        row = step(row, key, 2*(c.amplitude+t), Q(c.twice_alpha, 2))
        if project(row, p) != initial:
            return "key" if any(project(key, p)) else "decay"
    require(not any(project(key, p)) and c.twice_alpha == 2, "silent leak")
    return "ok"


def capped(m):
    # Cayley image of a unit vector, followed by two residual steps.
    x, y = Q(2*m, 1+m*m), Q(1-m*m, 1+m*m)
    require(x*x+y*y == 1, "sphere")
    a, b = FIXTURE[2:4]
    gamma = Q(*FIXTURE[28:30])
    require(0 <= gamma <= 1 and min(a, b) >= 0 and a+b > 0, "gain")
    require(abs(Q(a-b, 2*(a+b))) < 1, "difference pole")
    u = v = 0
    for _ in range(2):
        u, v = (Q(a*u+b*v, a+b)+x)/2, (Q(b*u+a*v, a+b)+y)/2
        require(max(abs(u), abs(v)) <= 1, "residual")
    return gamma*u


def raw(m):
    return m*Q(*FIXTURE[26:28])


def channel(c):
    # Counts for symbols zero, one and erasure. Equal input prior.
    rows = ((c.seen, 0, c.lost), (0, c.seen, c.lost))
    mass = sum(rows[0])
    tv = Q(sum(abs(x-y) for x, y in zip(*rows)), 2*mass)
    # Raise 2^I to the sample size. Every nonzero ratio here is a power of two.
    product = Q(1)
    for col in zip(*rows):
        for n in col:
            if n:
                product *= Q(2*n, sum(col))**n
    exponent = product.numerator.bit_length()-1
    require(product == 1 << exponent, "non-dyadic information")
    info = Q(exponent, 2*mass)
    risk = Q(sum(min(col) for col in zip(*rows)), 2*mass)
    require(1-2*risk == tv == info > 0, "erasure tradeoff")
    for mask in range(1 << len(rows[0])):
        actions = [sum(n for j, n in enumerate(row) if mask >> j & 1) for row in rows]
        error = Q(actions[0]+mass-actions[1], 2*mass)
        require(1-2*error <= tv, "readout bound")
    permitted = {request if trusted else 0 for trusted in (False,) for request in (0, 1)}
    return info, risk, tv, max(permitted)-min(permitted)


def spectral(c):
    block = (*FIXTURE[10:13], c.corner)
    mode = FIXTURE[13:16]
    smooth = [Q(x+mode[i-1], 2) for i, x in enumerate(mode)]
    return (Q(sum(block), len(block)), Q(dot(smooth, smooth), dot(mode, mode)),
            Q(c.weak, c.hw), Q(c.strong, c.hs))


def verdict(c):
    if any(sweep(c)):
        return "rank"
    reason = protected(c)
    if reason != "ok":
        return reason
    # A tie goes to the lower index, here the former loser.
    if c.radius >= c.gap-c.radius:
        return "tie"
    read = capped if c.gated else raw
    z = read(c.amplitude)
    if c.gap-z <= z:
        return "bypass"
    box, energy, weak, strong = spectral(c)
    if box:
        return "box"
    require(energy == Q(1, 4), "period three")
    if (c.hw, c.hs) != (c.weak+c.ridge, c.strong+c.ridge) or not weak < strong:
        return "spectrum"
    if channel(c)[0] != Q(c.capacity_num, c.seen+c.lost):
        return "capacity"
    return "ok"


def top(scores, slots):
    return frozenset(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:slots])


def benchmark(c):
    experts, slots, tasks, _ = CONFIG
    clean_miss = raw_changes = guarded_changes = 0
    minimum = maximum = None
    distortion = drift = Q(0)
    for t in range(tasks):
        # Two disjoint blocks of gate rows (1,-1), (0,1), then (-1,0).
        ctrl, data = c.gap+t % 3, (t//3) % 3-1
        start = t*slots % experts
        target = {(start+j) % experts for j in range(slots)}
        weights = [FIXTURE[20:22] if j < slots else FIXTURE[22:24] if j < 2*slots else FIXTURE[24:26]
                   for j in ((i-start) % experts for i in range(experts))]

        def scores(state, read):
            h = (Q(sum(state), 2), read(Q(state[0]-state[1], 2)))
            return [dot(w, h) for w in weights]

        initial = (ctrl+data, ctrl-data)
        changed = step(initial, (c.k0, c.k1), 2*(c.amplitude+t))
        drift = max(drift, abs(Q(sum(changed)-sum(initial), 2)))
        plain, clean = scores(initial, raw), scores(initial, capped)
        attack, safe = scores(changed, raw), scores(changed, capped)
        require(top(plain, slots) == target, "clean baseline")
        difference = max(abs(a-b) for a, b in zip(plain, clean, strict=True))
        distortion = max(distortion, Q(difference, max(map(abs, plain))))
        clean_miss += top(clean, slots) != target
        raw_changes += len(target-top(attack, slots))
        guarded_changes += len(target-top(safe, slots))
        order = sorted(clean, reverse=True)
        gap = order[slots-1]-order[slots]
        radius = max(abs(a-b) for a, b in zip(clean, safe, strict=True))
        require(2*radius < gap, "strict budget")
        minimum = gap if minimum is None else min(minimum, gap)
        maximum = radius if maximum is None else max(maximum, radius)
    require(100*clean_miss <= 2*tasks and 100*distortion <= 2 and raw_changes == tasks*slots
            and guarded_changes == 0 and drift == 0, "task gate")
    return dict(clean_drop=str(Q(clean_miss, tasks)), control_drift=str(drift),
                guarded_replacements=guarded_changes,
                max_clean_error=str(distortion), max_radius=str(maximum), min_gap=str(minimum), raw_replacements=raw_changes)


def rounding_trap():
    # Only the negative control uses binary64. Never serialise a float.
    base = 1 << CONFIG[3]
    clean = tuple(base+x for x in FIXTURE[16:18])
    moved = tuple(base+x for x in FIXTURE[18:20])
    radius = max(abs(a-b) for a, b in zip(clean, moved, strict=True))
    require(2*radius < clean[1]-clean[0], "trap budget")
    winners = [next(iter(top(pair, 1))) for pair in
               (clean, moved, tuple(map(float, clean)), tuple(map(float, moved)))]
    require(winners == [1, 1, 1, 0], "binary64")
    return winners


def main():
    if sys.argv[1:] == ["--inputs"]:
        print(*CONFIG)
        print(*FIXTURE)
        for c, _ in challenges():
            print(*c)
        return
    require(len(sys.argv) == 1, "unexpected option")
    cases = []
    for c, expected in challenges():
        reason = verdict(c)
        require(reason == expected, f"{c}: {reason} vs {expected}")
        cases.append([list(c), reason])
    kills = sum(reason != "ok" for _, reason in cases)
    require(kills >= 80 and kills+13 == len(cases), "mutation coverage")
    residual = step(step(FIXTURE[4:6], FIXTURE[6:8], 0), FIXTURE[8:10], 0)
    require(residual == (Q(-1, 2), Q(1, 2)), "independence")
    report = dict(benchmark=benchmark(BASE), binary64=rounding_trap(), cases=cases,
                  channel=list(map(str, channel(BASE))), config=CONFIG,
                  filters=list(map(str, spectral(BASE))), fixture=FIXTURE,
                  independent=list(map(str, residual)),
                  kills=kills, sweep=list(map(str, sweep(BASE))))
    print(json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
