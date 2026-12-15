import runpy
from pathlib import Path

import numpy as np


oracle = runpy.run_path(str(Path(__file__).with_name("lattice.py")))
check = oracle["check"]
TGRID = (2048, 4096, 8192, 16384)
SEEDS = (17, 61, 103, 149, 211, 313)
EYE = np.eye(8, dtype=np.float32)


def features(rng, book):
    w = rng.integers(-2048, 2049, size=(4, 8, 8))
    keys = rng.normal(size=(4, 8, 8))
    _, _, codes = oracle["encode"](w, 1024)
    ew = book[codes].reshape(4, 8, 8)*.5
    # Fit ternary scale on the very same source weights, pack five trits/byte;
    # grant this smaller-payload arm equal allocated model bytes by zero padding.
    s = min(range(512, 2049, 32), key=lambda s: oracle["errors"](w, s, "ternary"))
    digits = ((w > s/2).astype(int) - (w < -s/2) + 1).ravel()
    pow3 = 3**np.arange(5)
    packed = np.zeros(codes.nbytes, dtype=np.uint8)
    data = np.pad(digits, (0, -len(digits) % 5)).reshape(-1, 5) @ pow3
    packed[:len(data)] = data
    tw = ((packed[:, None]//pow3 % 3).ravel()[:w.size].reshape(w.shape)-1)*(s/1024)
    check(codes.nbytes == packed.nbytes == 64, "weight budget")
    def project(weight):
        k = (keys @ weight.transpose(0, 2, 1)).astype(np.float32)
        return k / np.linalg.norm(k, axis=-1, keepdims=True)
    return project(ew), project(tw)


def attention(k, v, q):
    logw = (k @ q)*16
    weight = np.exp(logw-logw.max())
    return np.bincount(v, weights=weight, minlength=8)/weight.sum()


class Heavy:
    """Causal H2O-style cumulative attention + protected recent half; oldest-first ties."""
    def __init__(self):
        self.buf = bytearray(512)
        self.cap = 13
        self.k = np.frombuffer(self.buf, np.float32, 104).reshape(13, 8)
        self.mass = np.frombuffer(self.buf, np.float32, 13, 416)
        self.v = np.frombuffer(self.buf, np.uint8, 13, 468)

    def add(self, k, v):
        n = self.buf[-1]
        if n:
            logits = (self.k[:n] @ k)*16
            att = np.exp(logits-logits.max())
            self.mass[:n] += att/att.sum()
        if n == self.cap:
            j = int(self.mass[:n-self.cap//2].argmin())
            for a in (self.k, self.v, self.mass):
                a[j:n-1] = a[j+1:n]
            n -= 1
        self.k[n], self.v[n], self.mass[n] = k, v, 0
        self.buf[-1] = n+1


class Window:
    def __init__(self):
        self.buf = bytearray(512)
        self.k = np.frombuffer(self.buf, np.float32, 120).reshape(15, 8)
        self.v = np.frombuffer(self.buf, np.uint8, 15, 480)

    def add(self, key, val):
        j = self.buf[-1]
        self.k[j], self.v[j] = key, val
        self.buf[-1] = (j+1) % 15


def update(P, M, k, v):
    # Rank-at-most-four Woodbury update; no serving snapshot enters the solve.
    kp = k @ P
    P -= (P @ k.T) @ np.linalg.solve(np.eye(len(k), dtype=np.float32) + kp @ k.T, kp)
    M += EYE[v].T @ k
