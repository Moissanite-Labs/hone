"""Equal-memory routed readout replay."""
import hashlib
import json
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent

base = runpy.run_path(str(HERE/"operators.py"))
check = base["check"]


def qi8(x):
    scale = np.array([abs(x).max()/np.float32(127)], "<f4")
    if scale[0] == 0:
        scale[0] = 1
    return scale.tobytes()+np.rint(x/scale).astype("i1").tobytes()


def di8(data):
    return (np.frombuffer(data, "<f4", count=1) *
            np.frombuffer(data, "i1", offset=4).astype("f4")).reshape(8, 8)


def qi4(x):
    scale = np.array([abs(x).max()/np.float32(7)], "<f4")
    if scale[0] == 0:
        scale[0] = 1
    z = np.rint(x.ravel()/scale).astype("i1").view("u1") & 15
    return scale.tobytes()+(z[::2] | (z[1::2] << 4)).tobytes()


def di4(data):
    z = np.frombuffer(data, "u1", offset=4)
    n = np.stack((z & 15, z >> 4), 1).astype("i1")
    return (((n ^ 8)-8).astype("f4")*np.frombuffer(data, "<f4", count=1)).reshape(8, 32)


class Online:
    """Symmetric P + dense M + refreshable signed-12-bit W in ONE 512 B arena."""
    tri = np.triu_indices(8)

    def __init__(self):
        self.arena = bytearray(512)
        self.u = np.frombuffer(self.arena, "<f4", count=36)
        self.u[:] = (4*base["EYE"])[self.tri]
        self.m = np.frombuffer(self.arena, "<f4", offset=144, count=64).reshape(8, 8)
        self.scale = np.frombuffer(self.arena, "<f4", offset=400, count=1)
        self.data = np.frombuffer(self.arena, "u1", offset=404, count=96).reshape(32, 3)

    def p(self):
        a = np.empty((8, 8), np.float32)
        a[self.tri] = a[self.tri[::-1]] = self.u
        return a

    def update(self, k, v):
        p = self.p()
        base["update"](p, self.m, k, v)
        self.u[:] = ((p+p.T)*np.float32(.5))[self.tri]

    def publish(self):
        w = self.m @ self.p()
        self.scale[0] = abs(w).max()/np.float32(2047) or np.float32(1)
        a, b = (np.rint(w/self.scale).astype("<i2").view("<u2").reshape(32, 2).T & 4095)
        self.data[:] = np.stack((a, (a >> 8) | (b << 4), b >> 4), -1).astype("u1")

    def decode(self):
        a, b, c = self.data.astype("i2").T
        z = np.stack((a | ((b & 15) << 8), (b >> 4) | (c << 4)), -1)
        return (((z ^ 2048)-2048).astype("f4")*self.scale).reshape(8, 8)


def run():
    book = base["oracle"]["book"]()
    ts = base["TGRID"]
    rows = {t: {} for t in ts}
    sizes = {}
    unload = 0.
    online_unload = 0.
    for seed in base["SEEDS"]:
        rng = np.random.default_rng(seed)
        e, _ = base["features"](rng, book)
        label = np.stack([rng.permutation(8) for _ in range(4)]).astype("u1")
        stream = rng.integers(4, 8, size=(ts[-1]//4, 4))
        for d in range(4):
            stream[:8, d] = rng.permutation(8)
        shuffled = np.stack([np.r_[rng.permutation(4), np.arange(4, 8)] for _ in range(4)])
        P = np.tile(base["EYE"]*4, (4, 1, 1))
        M = np.zeros_like(P)
        heavy = [base["Heavy"]() for _ in range(4)]
        win = [base["Window"]() for _ in range(4)]
        online = [Online() for _ in range(4)]
        begin = 0
        for t in ts:
            for d in range(4):
                ids = stream[begin:t//4, d]
                keys, vals = e[d, ids], label[d, ids]
                for k, v in zip(keys, vals):
                    heavy[d].add(k, v)
                    win[d].add(k, v)
                for j in range(0, len(keys), 4):
                    base["update"](P[d], M[d], keys[j:j+4], vals[j:j+4])
                    online[d].update(keys[j:j+4], vals[j:j+4])
                online[d].publish()
            begin = t//4
            w = M @ P
            composed = np.concatenate(w, axis=1)
            packed4 = qi4(composed)
            snapshots = [z.astype("<f2").tobytes() for z in w]
            serving = np.concatenate([np.frombuffer(s, "<f2").astype("f4").reshape(8, 8)
                                      for s in snapshots], axis=1)
            residual = serving.copy()
            osrv = np.concatenate([o.decode() for o in online], axis=1)
            ores = osrv.copy()
            for d in reversed(range(4)):
                residual[:, 8*d:8*d+8] -= np.frombuffer(snapshots[d], "<f2").reshape(8, 8)
                ores[:, 8*d:8*d+8] -= online[d].decode()
            unload = max(unload, float(abs(residual).max()))
            online_unload = max(online_unload, float(abs(ores).max()))
            for d in range(4):
                u, s, vt = np.linalg.svd(w[d], full_matrices=False)
                rank = np.stack((s[0]*u[:, 0], vt[0])).astype("<f4").tobytes()
                fac = (qi8(M[d]), qi8(P[d]))
                snap8 = qi8(w[d])
                h, win_d = heavy[d], win[d]
                sizes.update(dense=composed.nbytes, solo=w[d].nbytes,
                             h2o=h.k.nbytes+h.v.nbytes, window=win_d.k.nbytes+win_d.v.nbytes,
                             online12=online[d].data.nbytes+online[d].scale.nbytes,
                             fp16=len(snapshots[d]), int8=len(snap8), int8_MP=sum(map(len, fac)),
                             rank1=len(rank), dense_int4=len(packed4), shuffled=w[d].nbytes)
                for i, q in enumerate(e[d]):
                    lifted = np.zeros(32, np.float32)
                    lifted[d*8:d*8+8] = q
                    a, b = np.frombuffer(rank, "<f4").reshape(2, 8)
                    score = dict(dense=composed @ lifted, solo=w[d] @ q,
                                 online12=online[d].decode() @ q,
                                 fp16=np.frombuffer(snapshots[d], "<f2").astype("f4").reshape(8, 8) @ q,
                                 int8=di8(snap8) @ q, int8_MP=di8(fac[0]) @ (di8(fac[1]) @ q),
                                 rank1=a*(b @ q), dense_int4=di4(packed4) @ lifted,
                                 h2o=base["attention"](h.k, h.v, q),
                                 window=base["attention"](win_d.k, win_d.v, q),
                                 shuffled=w[d] @ e[d, shuffled[d, i]])
                    check(np.allclose(serving @ lifted, score["fp16"], atol=1e-6),
                          "quantized patch interference")
                    check(np.allclose(osrv @ lifted, score["online12"], atol=1e-6),
                          "online patch interference")
                    for name, val in score.items():
                        r = rows[t].setdefault(name, dict(hits=[0, 0], changed_vs_dense=[0, 0],
                                                         predictions=bytearray()))
                        g, pred = int(i >= 4), int(val.argmax())
                        r["hits"][g] += int(pred == label[d, i])
                        r["changed_vs_dense"][g] += int(pred != score["dense"].argmax())
                        r["predictions"].append(pred)
    for t, arms in rows.items():
        for a, z in arms.items():
            z["predictions_sha256"] = hashlib.sha256(z.pop("predictions")).hexdigest()
            z["bytes_query"] = sizes[a]
            z["h2o_over_bytes"] = str(F(sizes["h2o"], sizes[a]))
            z["retains_gain_and_3x"] = (z["hits"][0] >= arms["dense"]["hits"][0] and
                                       sizes["h2o"] >= 3*sizes[a])
    return dict(seeds=base["SEEDS"], trials_per_group=96, fp16_unload_max=unload,
                online_arena_per_skill=len(online[0].arena), online_unload_max=online_unload, results=rows)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
