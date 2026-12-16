import itertools
import random

import numpy as np


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(x, step, bounded=True):
    """Inputs in common integer units. Return doubled coordinates; optionally wire ranks."""
    x = np.asarray(x, dtype=np.int64).reshape(-1, 8)
    check(step > 0, "nonpositive scale")
    ix = np.arange(len(x))
    best = rank = cost = None
    for c, off in enumerate((-2, -3)):
        # a is a digit, q2=2*a+off. In either coset sum(a) must be even.
        target = 2*x - off*step
        a = (target + step) // (2*step)
        if bounded:
            a = a.clip(0, 3)
        err = 2*step*a - target
        odd = a.sum(1) % 2 != 0
        # Cheapest one-coordinate parity repair, considering both directions
        # (clipping can make the preferred unrestricted direction infeasible).
        up, down = 4*step*(step + err), 4*step*(step - err)
        if bounded:
            up[a == 3] = down[a == 0] = np.iinfo(np.int64).max
        j = np.minimum(up, down).argmin(1)
        a[ix[odd], j[odd]] += np.where(up[ix, j] < down[ix, j], 1, -1)[odd]
        q = 2*a + off
        d = ((2*x - step*q)**2).sum(1)
        if c == 0:
            cost, best = d.copy(), q.copy()
            rank = np.zeros(len(x), dtype=np.uint16)
        use = (d < cost) if c else np.ones(len(x), dtype=bool)
        best[use], cost[use] = q[use], d[use]
        if bounded:
            word = ((a[:, :7] << (2*np.arange(7))).sum(1)
                    + ((a[:, 7]//2) << 14) + (c << 15))
            rank[use] = word[use]
    return best, cost, rank if bounded else None


def book():
    # Enumeration by parity and Cartesian product, independent of encoder repair.
    b = np.empty((65536, 8), dtype=np.int8)
    for c, off in enumerate((-2, -3)):
        for prefix in itertools.product(range(4), repeat=7):
            lo = sum(prefix) % 2
            n = sum(a * 4**i for i, a in enumerate(prefix))
            for hi in (0, 1):
                b[n + 16384*hi + 32768*c] = tuple(2*a+off for a in (*prefix, lo+2*hi))
    return b


def samples(seed, n):
    rng = random.Random(seed)
    g = np.array([[round(1024*rng.gauss(0, 1)) for _ in range(8)] for _ in range(n)])
    h = np.array([[round(1024*rng.gauss(0, 1)*(8 if rng.random() < .025 else 1))
                   for _ in range(8)] for _ in range(n)])
    # H16/4 is exactly orthonormal over Q; no irrational sqrt(8) or float FWHT.
    H = np.array([[(-1)**((i & j).bit_count()) for i in range(16)] for j in range(16)])
    rot = (h.reshape(-1, 16) @ H).reshape(-1, 8)
    check(int((rot*rot).sum()) == 16*int((h*h).sum()), "rotation energy")
    return dict(gaussian=(g, 1024), outlier=(h, 1024), outlier_h16=(rot, 4096))


def errors(x, scale, arm):
    if arm == "e8":
        return int(encode(x, scale)[1].sum())
    # Uniform INT2 mid-rise {-1.5,-.5,.5,1.5} vs mid-tread ternary.
    levels = (-2, 0, 2) if arm == "ternary" else (-3, -1, 1, 3)
    return int(np.minimum.reduce([(2*x-scale*q)**2 for q in levels]).sum())


# Five-large-coordinate masks from Cornell-RelaxML/quip-sharp, latticee8_padded12.py,
# commit 1d8f873e9a2a8b86b12bb1064c312c5689b77d98. Same points, different wire order.
N12 = (241, 242, 244, 248, 55, 87, 103, 151, 167, 199, 59, 91, 107, 155, 171,
       203, 61, 93, 109, 157, 173, 206, 62, 94, 110, 158, 174, 236, 115)


def member(q4, shifted):
    z = q4.astype(np.int32) - int(shifted)
    return ((z % 2 == 0).all(1) & ((z-z[:, :1]) % 4 == 0).all(1)
            & (z.sum(1) % 8 == 0))


def table(bits):
    if bits == 16:
        base = [a for a in itertools.product((1, 3, 5), repeat=8) if sum(k*k for k in a) <= 40]
        check(len(base) == 227, "abs shell")
        masks = N12
    elif bits == 12:
        base = [(1,)*8]
        masks = [1 << j for j in range(8)] + [3 << j for j in range(7)]
    else:
        raise ValueError(bits)
    base.extend(tuple(1+2*((m >> j) & 1) for j in range(8)) for m in masks)
    t = np.array(base, np.int8)
    t[:, 7] *= (1-2*((t.sum(1)//2) % 2)).astype(np.int8)
    check((t.sum(1) % 4 == 0).all() and t.nbytes == 8*(1 << (bits-8)), "representative")
    return t


def shifted_book(t):
    q = []
    for s in range(256):
        neg = [(s >> j) & 1 for j in range(7)]
        signs = 1-2*np.array(neg+[sum(neg) % 2], np.int8)
        q.append(2*t*signs + (1 if s < 128 else -1))
    b = np.stack(q, axis=1).reshape(-1, 8)
    check(member(b, True).all() and not b.sum(0).any(), "shifted membership/mean")
    return b


def support(x, b):
    # For every occupied norm compute max x.q. Reuse that support for all
    # positive scales: the winning point within a shell is scale-independent.
    bound = int(abs(x).max())*int(abs(b).max())*8
    check(bound < 2**53, "integer dot not exact in binary64")
    dtype = np.float32 if bound < 2**24 else np.float64
    x = x.astype(dtype)
    norm = (b.astype(np.int32)**2).sum(1)
    r = np.unique(norm)
    best = np.empty((len(x), len(r)), np.int64)
    for j, n in enumerate(r):
        bt = np.ascontiguousarray(b[norm == n].astype(dtype).T)
        for lo in range(0, len(x), 96):
            best[lo:lo+96, j] = (x[lo:lo+96] @ bt).max(1)
    return 8*best, r


def pack(words, bits):
    if bits == 16:
        return words.astype("<u2").view("u1")
    a, b = words[:, ::2], words[:, 1::2]
    return np.stack((a, (a >> 8) | (b << 4), b >> 4), -1).astype("u1").reshape(len(a), -1)


def unpack(data, bits):
    if bits == 16:
        return data.view("<u2")
    a, b, c = data.astype("u2").reshape(len(data), -1, 3).transpose(2, 0, 1)
    return np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), -1).reshape(len(data), -1)


def decode_rows(words, t):
    s = words & 127
    neg = (s[..., None] >> np.arange(7)) & 1
    flip = np.concatenate((neg, neg.sum(-1, keepdims=True) % 2), axis=-1).astype("i1")
    return 2*t[words >> 8]*(1-2*flip)+np.where(words & 128, -1, 1)[..., None].astype("i1")
