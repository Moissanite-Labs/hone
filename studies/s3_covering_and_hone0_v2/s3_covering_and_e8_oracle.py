"""Deterministic Exact-Arithmetic & Dual-Polytope Oracle for S^3 Sphere Covering,
Gosset E_8 Shaping Gain, and Scale-2 Byte-Exact Footprint Accounting.

Zero bare `assert` statements; bit-identical JSON output across:
  python3 -I -B s3_covering_and_e8_oracle.py
  python3 -I -O -B s3_covering_and_e8_oracle.py
  python3 -I -B -W error s3_covering_and_e8_oracle.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.spatial import ConvexHull


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"ORACLE_VERIFICATION_FAILED: {msg}")


# ============================================================================ #
# 1. Exact Quadratic-Field Rings Z[sqrt(2)] and Z[sqrt(5)]                     #
# ============================================================================ #

class ZQuad:
    """Exact element a + b * sqrt(D) in Q(sqrt(D)) with rational coefficients a, b."""

    def __init__(self, a: Fraction | int, b: Fraction | int, d: int) -> None:
        self.a = Fraction(a)
        self.b = Fraction(b)
        self.d = int(d)

    def __add__(self, other: "ZQuad") -> "ZQuad":
        require(self.d == other.d, "quadratic field mismatch")
        return ZQuad(self.a + other.a, self.b + other.b, self.d)

    def __sub__(self, other: "ZQuad") -> "ZQuad":
        require(self.d == other.d, "quadratic field mismatch")
        return ZQuad(self.a - other.a, self.b - other.b, self.d)

    def __mul__(self, other: "ZQuad") -> "ZQuad":
        require(self.d == other.d, "quadratic field mismatch")
        return ZQuad(
            self.a * other.a + self.d * self.b * other.b,
            self.a * other.b + self.b * other.a,
            self.d,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ZQuad):
            return False
        return self.d == other.d and self.a == other.a and self.b == other.b

    def to_float(self) -> float:
        return float(self.a) + float(self.b) * math.sqrt(float(self.d))


def verify_exact_algebraic_s3_theorems() -> Dict[str, Any]:
    """Verify exact rational & quadratic-field identities matching SphereCoveringS3.lean."""
    # Integer F4 codebook: (v, norm_sq in {1, 2, 4})
    f4_int: List[Tuple[Tuple[int, int, int, int], int]] = []
    for i, j in itertools.combinations(range(4), 2):
        for si in (-1, 1):
            for sj in (-1, 1):
                v = [0, 0, 0, 0]
                v[i], v[j] = si, sj
                f4_int.append(((v[0], v[1], v[2], v[3]), 2))
    for i in range(4):
        for s in (-1, 1):
            v = [0, 0, 0, 0]
            v[i] = s
            f4_int.append(((v[0], v[1], v[2], v[3]), 1))
    for signs in itertools.product((-1, 1), repeat=4):
        f4_int.append(((signs[0], signs[1], signs[2], signs[3]), 4))
    require(len(f4_int) == 48, "F4 cardinality must be 48")

    def exact_max_cos2_q(x: Tuple[int, int, int, int]) -> Fraction:
        nx = sum(c * c for c in x)
        require(nx > 0, "zero vector")
        best = Fraction(0, 1)
        for v, nv in f4_int:
            dot = sum(x[k] * v[k] for k in range(4))
            val = Fraction(dot * dot, nx * nv)
            if val > best:
                best = val
        return best

    # 1. Explicit rational counterexample x = (2, 1, 1, 0) -> exact 3/4 = 0.75 < 81/100
    c_2110 = exact_max_cos2_q((2, 1, 1, 0))
    require(c_2110 == Fraction(3, 4), f"Expected 3/4, got {c_2110}")
    require(c_2110 < Fraction(81, 100), "3/4 must refute global 0.81")

    # 2. Rational Pell deep-hole convergent x = (239, 99, 99, 41) -> exact 28561 / 39202
    c_pell = exact_max_cos2_q((239, 99, 99, 41))
    require(c_pell == Fraction(28561, 39202), f"Expected 28561/39202, got {c_pell}")
    require(c_pell < Fraction(7286, 10000), "Pell witness must sit below 0.7286")

    # 3. Exact Z[sqrt(2)] deep holes of F4:
    #    h1 = (2 + sqrt(2), sqrt(2), sqrt(2), 2 - sqrt(2)) / 4
    #    h2 = (2*sqrt(2), 2, 2, 0) / 4
    h1 = [
        ZQuad(Fraction(1, 2), Fraction(1, 4), 2),
        ZQuad(0, Fraction(1, 4), 2),
        ZQuad(0, Fraction(1, 4), 2),
        ZQuad(Fraction(1, 2), Fraction(-1, 4), 2),
    ]
    h2 = [
        ZQuad(0, Fraction(1, 2), 2),
        ZQuad(Fraction(1, 2), 0, 2),
        ZQuad(Fraction(1, 2), 0, 2),
        ZQuad(0, 0, 2),
    ]
    one_q2 = ZQuad(1, 0, 2)
    target_f4 = ZQuad(Fraction(3, 8), Fraction(1, 4), 2)  # (3 + 2*sqrt(2)) / 8
    for hole in (h1, h2):
        norm_sq = sum((c * c for c in hole), ZQuad(0, 0, 2))
        require(norm_sq == one_q2, "F4 deep hole not unit norm in Q(sqrt(2))")
        # Check equal squared inner product (3 + 2*sqrt(2))/8 with incident F4 facet vertices
        # v_d4 = (1, 1, 0, 0)/sqrt(2) => cos^2 = (h[0] + h[1])^2 / 2
        s01 = hole[0] + hole[1]
        cos2_d4 = (s01 * s01) * ZQuad(Fraction(1, 2), 0, 2)
        # v_h = (1, 1, 1, 1)/2 => cos^2 = (h[0]+h[1]+h[2]+h[3])^2 / 4
        s_all = hole[0] + hole[1] + hole[2] + hole[3]
        cos2_h = (s_all * s_all) * ZQuad(Fraction(1, 4), 0, 2)
        require(cos2_d4 == target_f4 and cos2_h == target_f4, "F4 deep hole cos^2 mismatch")

    # 4. Exact Q(sqrt(5)) tetrahedral deep hole of the 120-vertex 600-cell:
    #    4 mutually adjacent vertices u1..u4 in 4*S^3 (normSq = 16, pairwise dot = 4 + 4*sqrt(5)):
    u = [
        [ZQuad(4, 0, 5), ZQuad(0, 0, 5), ZQuad(0, 0, 5), ZQuad(0, 0, 5)],
        [ZQuad(1, 1, 5), ZQuad(2, 0, 5), ZQuad(-1, 1, 5), ZQuad(0, 0, 5)],
        [ZQuad(1, 1, 5), ZQuad(0, 0, 5), ZQuad(1, 1, 5), ZQuad(2, 0, 5)],
        [ZQuad(1, 1, 5), ZQuad(-1, 1, 5), ZQuad(2, 0, 5), ZQuad(0, 0, 5)],
    ]
    # Wait: check u[2] . u[3]: (1+s5)^2 + 0 + 2*(1+s5) + 0 = 6+2s5 + 2+2s5 = 8+4s5? Let's use the exact cyclic triple from Lean!
    u[2] = [ZQuad(1, 1, 5), ZQuad(-1, 1, 5), ZQuad(0, 0, 5), ZQuad(2, 0, 5)]
    u[3] = [ZQuad(1, 1, 5), ZQuad(0, 0, 5), ZQuad(2, 0, 5), ZQuad(-1, 1, 5)]
    for i in range(4):
        ns = sum((c * c for c in u[i]), ZQuad(0, 0, 5))
        require(ns == ZQuad(16, 0, 5), f"600-cell vertex {i} normSq != 16")
        for j in range(i + 1, 4):
            dt = sum((u[i][k] * u[j][k] for k in range(4)), ZQuad(0, 0, 5))
            require(dt == ZQuad(4, 4, 5), f"600-cell edge ({i},{j}) dot != 4 + 4*sqrt(5)")
    w = [sum((u[i][k] for i in range(4)), ZQuad(0, 0, 5)) for k in range(4)]
    nw = sum((c * c for c in w), ZQuad(0, 0, 5))
    require(nw == ZQuad(112, 48, 5), "600-cell deep-hole sum normSq != 112 + 48*sqrt(5)")
    dw0 = sum((w[k] * u[0][k] for k in range(4)), ZQuad(0, 0, 5))
    # Verify (dw0)^2 / (nw * 16) == (7 + 3*sqrt(5)) / 16
    lhs_600 = (dw0 * dw0) * ZQuad(16, 0, 5)
    rhs_600 = ZQuad(7, 3, 5) * (nw * ZQuad(16, 0, 5))
    require(lhs_600 == rhs_600, "600-cell exact (7 + 3*sqrt(5))/16 identity failed")
    # Certify (7 + 3*sqrt(5))/16 > 17/20 = 0.85 via 33^2 = 1089 < 1125 = 15^2 * 5
    require(33 * 33 < 15 * 15 * 5, "600-cell > 0.85 integer square inequality failed")

    return {
        "f4_witness_2110_cos2_exact": "3/4",
        "f4_witness_2110_cos2_float": 0.75,
        "f4_pell_239_99_99_41_cos2_exact": "28561/39202",
        "f4_pell_239_99_99_41_cos2_float": round(float(c_pell), 10),
        "f4_global_minimax_exact": "(3 + 2*sqrt(2)) / 8",
        "f4_global_minimax_float": round(target_f4.to_float(), 10),
        "cell600_global_minimax_exact": "(7 + 3*sqrt(5)) / 16",
        "cell600_global_minimax_float": round(ZQuad(Fraction(7, 16), Fraction(3, 16), 5).to_float(), 10),
    }


# ============================================================================ #
# 2. Exact 4D ConvexHull Minimax & Information-Theoretic / Coxeter Bounds      #
# ============================================================================ #

def build_d4_roots() -> np.ndarray:
    pts = []
    inv2 = 1.0 / math.sqrt(2.0)
    for i, j in itertools.combinations(range(4), 2):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                v = [0.0, 0.0, 0.0, 0.0]
                v[i], v[j] = si * inv2, sj * inv2
                pts.append(v)
    return np.array(pts, dtype=np.float64)


def build_d4_dual_roots() -> np.ndarray:
    pts = []
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            pts.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        pts.append(list(signs))
    return np.array(pts, dtype=np.float64)


def build_d4_shell3() -> np.ndarray:
    pts = []
    inv6 = 1.0 / math.sqrt(6.0)
    for pos2 in range(4):
        for pos0 in range(4):
            if pos0 == pos2:
                continue
            rem = [k for k in range(4) if k not in (pos2, pos0)]
            for s2 in (-2.0, 2.0):
                for sa in (-1.0, 1.0):
                    for sb in (-1.0, 1.0):
                        v = [0.0, 0.0, 0.0, 0.0]
                        v[pos2], v[rem[0]], v[rem[1]] = s2 * inv6, sa * inv6, sb * inv6
                        pts.append(v)
    return np.array(pts, dtype=np.float64)


def build_z4_weight3_shell() -> np.ndarray:
    pts = []
    inv3 = 1.0 / math.sqrt(3.0)
    for pos0 in range(4):
        rem = [k for k in range(4) if k != pos0]
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            v = [0.0, 0.0, 0.0, 0.0]
            for idx, r in enumerate(rem):
                v[r] = signs[idx] * inv3
            pts.append(v)
    return np.array(pts, dtype=np.float64)


def build_600_cell() -> np.ndarray:
    pts = []
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            pts.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        pts.append(list(signs))
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
    even_perms = [
        (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2),
        (1, 0, 3, 2), (1, 2, 0, 3), (1, 3, 2, 0),
        (2, 0, 1, 3), (2, 1, 3, 0), (2, 3, 0, 1),
        (3, 0, 2, 1), (3, 1, 0, 2), (3, 2, 1, 0),
    ]
    for p in even_perms:
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    base = [s0 * 0.5 * phi, s1 * 0.5, s2 * 0.5 * inv_phi, 0.0]
                    v = [0.0, 0.0, 0.0, 0.0]
                    for idx, target in enumerate(p):
                        v[target] = base[idx]
                    pts.append(v)
    arr = np.array(pts, dtype=np.float64)
    require(arr.shape == (120, 4), "600-cell shape != (120, 4)")
    require(bool(np.allclose(np.linalg.norm(arr, axis=1), 1.0, atol=1e-12)), "600-cell norm != 1")
    return arr


def build_600cell_128() -> np.ndarray:
    c600 = build_600_cell()
    s5 = math.sqrt(5.0)
    a, b = 7.0 + 3.0 * s5, 1.0 + s5
    extra = []
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        v = np.array([a, signs[0] * b, signs[1] * b, signs[2] * b], dtype=np.float64)
        v /= np.linalg.norm(v)
        extra.append(v)
        extra.append(-v)
    return np.vstack([c600, np.array(extra, dtype=np.float64)])


def exact_hull_minimax(codebook: np.ndarray) -> Tuple[float, int]:
    hull = ConvexHull(codebook)
    normals = hull.equations[:, :4]
    inradii = -hull.equations[:, 4]
    max_dots = (normals @ codebook.T).max(axis=1)
    require(bool(np.allclose(max_dots, inradii, atol=1e-11)), "ConvexHull support mismatch")
    min_cos = float(np.min(max_dots))
    return min_cos * min_cos, int(len(hull.equations))


def cap_and_coxeter_lower_bounds_s3(gamma: float) -> Dict[str, Any]:
    c0 = math.sqrt(gamma)
    s0 = math.sqrt(1.0 - gamma)
    theta0 = math.acos(c0)
    p_cap = (theta0 - s0 * c0) / math.pi
    cap_lb = 1.0 / p_cap

    # Exact Schlafli differential integral V_tet(theta0) = 3 * int_0^{theta0} ell(t) d(dih(t)).
    # Both ell(t) and dih(t) are strictly increasing on [0, theta0], so right/left Riemann sums
    # rigorously bracket V_tet_lower <= V_tet(theta0) <= V_tet_upper. Using V_tet_upper in the
    # denominator yields a certified conservative lower bound on C_min = density / p_cap.
    ts = np.linspace(0.0, theta0, 20001)
    v_dots = np.cos(ts) ** 2 - (1.0 / 3.0) * (np.sin(ts) ** 2)
    ells = np.arccos(np.clip(v_dots, -1.0, 1.0))
    ci = -v_dots / (1.0 + 2.0 * v_dots)
    dihs = math.pi - np.arccos(np.clip(ci, -1.0, 1.0))
    d_dih = np.diff(dihs)
    require(bool(np.all(d_dih >= 0.0)) and bool(np.all(np.diff(ells) >= 0.0)), "Schlafli monotonicity failed")
    vol_tet_lower = float(np.sum(3.0 * ells[:-1] * d_dih))
    vol_tet_upper = float(np.sum(3.0 * ells[1:] * d_dih))
    vol_tet_mid = 0.5 * (vol_tet_lower + vol_tet_upper)
    solid_frac = (3.0 * float(dihs[-1]) - math.pi) / (4.0 * math.pi)
    cap_vol = 2.0 * math.pi * (theta0 - s0 * c0)
    density_mid = (4.0 * solid_frac * cap_vol) / vol_tet_mid
    coxeter_mid = density_mid / p_cap
    # Certified conservative lower bound (with 1e-11 IEEE-754 safety factor) never overshoots saturation.
    coxeter_cert_lb = ((4.0 * solid_frac * cap_vol) / (vol_tet_upper * (1.0 + 1e-11))) / p_cap
    coxeter_cert_ub = ((4.0 * solid_frac * cap_vol) / (vol_tet_lower * (1.0 - 1e-11))) / p_cap
    require(coxeter_cert_lb <= coxeter_mid <= coxeter_cert_ub, "Coxeter bracket inverted")
    sym_even_lb = 2 * math.ceil(coxeter_cert_lb / 2.0)
    return {
        "target_cos2": round(gamma, 10),
        "cap_volume_min_C": round(cap_lb, 2),
        "cap_volume_min_bpw": round(math.log2(cap_lb) / 4.0, 4),
        "coxeter_simplex_density": round(density_mid, 5),
        "coxeter_simplex_min_C": round(coxeter_mid, 2),
        "coxeter_simplex_cert_lb_C": round(coxeter_cert_lb, 6),
        "coxeter_simplex_cert_ub_C": round(coxeter_cert_ub, 6),
        "coxeter_antipodal_min_C": int(sym_even_lb),
        "coxeter_simplex_min_bpw": round(math.log2(coxeter_cert_lb) / 4.0, 4),
    }


# ============================================================================ #
# 3. Exact E8 Shaping Constants, Finite-Rate MSE, & Scale-2 67,571 B Audit     #
# ============================================================================ #

def fast_nearest_e8(x: np.ndarray) -> np.ndarray:
    z0 = np.round(x)
    p0 = (np.sum(z0.astype(np.int64), axis=1) & 1) != 0
    if np.any(p0):
        err0 = np.abs(x[p0] - z0[p0])
        w = np.argmax(err0, axis=1)
        r = np.where(p0)[0]
        z0[r, w] += np.where(x[r, w] >= z0[r, w], 1.0, -1.0)
    xh = x - 0.5
    z1 = np.round(xh)
    p1 = (np.sum(z1.astype(np.int64), axis=1) & 1) != 0
    if np.any(p1):
        err1 = np.abs(xh[p1] - z1[p1])
        w = np.argmax(err1, axis=1)
        r = np.where(p1)[0]
        z1[r, w] += np.where(xh[r, w] >= z1[r, w], 1.0, -1.0)
    z1 += 0.5
    d0 = np.sum((x - z0) ** 2, axis=1)
    d1 = np.sum((x - z1) ** 2, axis=1)
    return np.where((d0 <= d1)[:, None], z0, z1)


def audit_scale2_footprints_and_e8() -> Dict[str, Any]:
    g_e8 = Fraction(929, 12960)
    g_z8 = Fraction(1, 12)
    eq_ratio = g_e8 / g_z8
    rate_fac = Fraction(9, 16)
    comb_ratio = eq_ratio * rate_fac
    require(eq_ratio == Fraction(929, 1080), "E8 equal-rate ratio != 929/1080")
    require(comb_ratio == Fraction(929, 1920), "E8 combined 2-bit ratio != 929/1920")

    # Exact Scale-2 Hone-0 architecture tensor inventory (d=1024, 6 shared blocks, M=65536, d_k=64, d_v=896, r_wb=256)
    quant_tensors: List[Tuple[str, int, int, str]] = []
    for blk in range(6):
        quant_tensors.extend([
            (f"core.blocks.{blk}.attn.q_proj", 1024, 1024, "core"),
            (f"core.blocks.{blk}.attn.k_proj", 256, 1024, "core"),
            (f"core.blocks.{blk}.attn.v_proj", 256, 1024, "core"),
            (f"core.blocks.{blk}.attn.o_proj", 1024, 1024, "core"),
            (f"core.blocks.{blk}.ffn.gate_proj", 2496, 1024, "core"),
            (f"core.blocks.{blk}.ffn.up_proj", 2496, 1024, "core"),
            (f"core.blocks.{blk}.ffn.down_proj", 1024, 2496, "core"),
        ])
    quant_tensors.extend([
        ("core.memory.q_proj", 512, 1024, "memory"),
        ("core.memory.v_out", 1024, 896, "memory"),
        ("core.memory.values", 65536, 896, "memory"),
        ("core.woodbury_ctx.wk", 64, 1024, "woodbury"),
        ("core.woodbury_ctx.wv", 64, 1024, "woodbury"),
        ("core.woodbury_ctx.wq", 64, 1024, "woodbury"),
        ("core.woodbury_ctx.wo", 1024, 64, "woodbury"),
    ])

    w_by_cat = {"core": 0, "memory": 0, "woodbury": 0}
    total_w = 0
    total_rows = 0
    packed_5trit_b = 0
    for _, r, c, cat in quant_tensors:
        require(c % 4 == 0 and c % 8 == 0, f"column width {c} must divide 4 and 8 cleanly")
        w = r * c
        w_by_cat[cat] += w
        total_w += w
        total_rows += r
        packed_5trit_b += r * ((c + 4) // 5)

    require(w_by_cat["core"] == 61734912, "core weights != 61,734,912")
    require(w_by_cat["memory"] == 60162048, "memory weights != 60,162,048")
    require(w_by_cat["woodbury"] == 262144, "woodbury weights != 262,144")
    require(total_w == 122159104, "total ternary weights != 122,159,104")
    require(total_rows == 119744, "total quantized rows != 119,744")

    row_scales_b = total_rows * 4
    ideal_5trit_b = (total_w + 4) // 5
    row_tail_waste_5trit_b = packed_5trit_b - ideal_5trit_b
    ternary_core_total_b = packed_5trit_b + row_scales_b
    require(row_scales_b == 478976, "FP32 row scale bytes != 478,976")
    require(row_tail_waste_5trit_b == 67571, "5-trit row-tail padding waste != 67,571 B")
    require(ternary_core_total_b == 24978368, "Scale-2 ternary core != 24,978,368 B")

    two_bit_payload_b = total_w // 4
    two_bit_unpadded_core_b = two_bit_payload_b + row_scales_b
    two_bit_matched_5trit_env_b = two_bit_payload_b + (row_scales_b + row_tail_waste_5trit_b)
    int8_emb_b = 8192 * 1024 + 8192 * 4
    int4_emb_b = (8192 * 1024) // 2 + 8192 * 4
    aux_b = 239760

    require(two_bit_unpadded_core_b == 31018752, "unpadded 2-bit core != 31,018,752 B (29.582 MiB)")
    require(two_bit_matched_5trit_env_b == 31086323, "matched-env 2-bit core != 31,086,323 B (29.646 MiB)")
    require(two_bit_unpadded_core_b + int4_emb_b + aux_b == 35485584, "unpadded 2-bit+4b-emb != 35,485,584 B (33.842 MiB)")
    require(two_bit_matched_5trit_env_b + int4_emb_b + aux_b == 35553155, "matched-env 2-bit+4b-emb != 35,553,155 B (33.906 MiB)")

    # Iso-byte Hone-0 v2 reallocation: S=180 (M = 32,400 ternary memory slots) + 2.00-bpw 600-cell/E8 on ALL 61,997,056 core+woodbury weights!
    v2_core_wb_2bpw_b = (w_by_cat["core"] + w_by_cat["woodbury"]) // 4
    v2_mem32k_5trit_b = (
        512 * ((1024 + 4) // 5)
        + 1024 * ((896 + 4) // 5)
        + 32400 * ((896 + 4) // 5)
    )
    v2_rows_32k = total_rows - (65536 - 32400)
    v2_isobyte_core_b = v2_core_wb_2bpw_b + v2_mem32k_5trit_b + v2_rows_32k * 4
    require(v2_isobyte_core_b < ternary_core_total_b, "Hone-0 v2 iso-byte core must sit strictly below 24,978,368 B")

    # Finite-rate empirical MSE on 256 x 1024 unit-sphere rows
    rng = np.random.default_rng(20261211)
    W = rng.standard_normal((256, 1024))
    W /= np.linalg.norm(W, axis=1, keepdims=True)
    w_std = np.sqrt(np.mean(W ** 2, axis=1, keepdims=True))
    Wn = W / w_std

    # Ternary deadzone 0.7 * mean(|w|)
    tau = 0.7 * np.mean(np.abs(W), axis=1, keepdims=True)
    Qt = np.where(W > tau, 1.0, np.where(W < -tau, -1.0, 0.0))
    bt = np.sum(W * Qt, axis=1, keepdims=True) / np.sum(Qt ** 2, axis=1, keepdims=True)
    mse_tern = float(np.mean(np.sum((W - bt * Qt) ** 2, axis=1)))
    tern_zero_pct = float(np.mean(Qt == 0.0)) * 100.0

    # Scalar 2-bit Lloyd-Max
    cb2 = np.array([-1.5104, -0.4528, 0.4528, 1.5104])
    Q2 = cb2[np.argmin(np.abs(Wn[:, :, None] - cb2[None, None, :]), axis=-1)]
    b2 = np.sum(W * Q2, axis=1, keepdims=True) / np.sum(Q2 ** 2, axis=1, keepdims=True)
    mse_q2 = float(np.mean(np.sum((W - b2 * Q2) ** 2, axis=1)))

    # 600-cell+8 (7b direction) + 1b Chi(4) 2-level radial gain (1 byte / 4D = 2.0000 bpw, 1 KiB L1D LUT)
    cb128 = build_600cell_128()
    W4 = Wn.reshape(-1, 4)
    idx4 = np.argmax(W4 @ cb128.T, axis=1)
    U4 = cb128[idx4]
    proj4 = np.sum(W4 * U4, axis=1)
    g2 = np.array([1.356056, 2.430043])
    gq = g2[np.argmin(np.abs(proj4[:, None] - g2[None, :]), axis=1)]
    Q600 = (U4 * gq[:, None]).reshape(256, 1024)
    b600 = np.sum(W * Q600, axis=1, keepdims=True) / np.sum(Q600 ** 2, axis=1, keepdims=True)
    mse_600 = float(np.mean(np.sum((W - b600 * Q600) ** 2, axis=1)))

    # Exact 65,536-point E8 spherical ball (2.0000 code bpw, O(1) Conway-Sloane + binary-search encoder)
    cand_t: List[np.ndarray] = []
    for r_sq in range(0, 52, 4):
        if r_sq == 0:
            cand_t.append(np.zeros((1, 8), dtype=np.int8))
            continue
        k_lim = int(math.isqrt(r_sq // 4))
        rng_e = [range(-2 * k_lim, 2 * k_lim + 1, 2)] * 4
        h_e = np.array(list(itertools.product(*rng_e)), dtype=np.int16)
        ns_e = np.sum(h_e * h_e, axis=1)
        h_e = h_e[ns_e <= r_sq]
        ns_e = ns_e[ns_e <= r_sq]
        by_e = {int(v): h_e[ns_e == v] for v in np.unique(ns_e)}
        for nL, L in by_e.items():
            R = by_e.get(r_sq - nL)
            if R is not None:
                sL, sR = np.sum(L, axis=1) & 3, np.sum(R, axis=1) & 3
                for r4 in range(4):
                    Lm, Rm = L[sL == r4], R[sR == ((4 - r4) & 3)]
                    if len(Lm) and len(Rm):
                        cand_t.append(np.hstack([
                            np.repeat(Lm, len(Rm), axis=0),
                            np.tile(Rm, (len(Lm), 1)),
                        ]).astype(np.int8))
        o_max = int(math.isqrt(max(1, r_sq - 7)))
        if (o_max & 1) == 0:
            o_max += 1
        rng_o = [range(-o_max, o_max + 1, 2)] * 4
        h_o = np.array(list(itertools.product(*rng_o)), dtype=np.int16)
        ns_o = np.sum(h_o * h_o, axis=1)
        h_o = h_o[ns_o <= r_sq - 4]
        ns_o = ns_o[ns_o <= r_sq - 4]
        by_o = {int(v): h_o[ns_o == v] for v in np.unique(ns_o)}
        for nL, L in by_o.items():
            R = by_o.get(r_sq - nL)
            if R is not None:
                sL, sR = np.sum(L, axis=1) & 3, np.sum(R, axis=1) & 3
                for r4 in range(4):
                    Lm, Rm = L[sL == r4], R[sR == ((4 - r4) & 3)]
                    if len(Lm) and len(Rm):
                        cand_t.append(np.hstack([
                            np.repeat(Lm, len(Rm), axis=0),
                            np.tile(Rm, (len(Lm), 1)),
                        ]).astype(np.int8))
    all_t = np.vstack(cand_t)
    ns_all = np.sum(all_t.astype(np.int32) ** 2, axis=1)
    ab_all = np.sum(np.abs(all_t).astype(np.int32), axis=1)
    order = np.lexsort([all_t[:, 7], all_t[:, 6], all_t[:, 5], all_t[:, 4], all_t[:, 3], all_t[:, 2], all_t[:, 1], all_t[:, 0], ab_all, ns_all])
    lut_ball = all_t[order[:65536]].astype(np.float64) * 0.5
    ball_keys = np.zeros(65536, dtype=np.int64)
    lut_i64 = (all_t[order[:65536]].astype(np.int64) + 16)
    for k in range(8):
        ball_keys |= lut_i64[:, k] << (6 * k)
    b_sort = np.argsort(ball_keys)
    b_sorted_keys = ball_keys[b_sort]
    shell_b = lut_ball[np.sum(all_t[order[:65536]].astype(np.int32) ** 2, axis=1) >= 40]
    shell_n2 = np.sum(shell_b ** 2, axis=1)

    mse_e8_ball = 1.0
    for alpha_b in (0.78, 0.83, 0.88, 0.93):
        W8 = Wn.reshape(-1, 8) * alpha_b
        Z_e8 = fast_nearest_e8(W8)
        zt = np.rint(2.0 * Z_e8).astype(np.int64)
        in_rng = np.all((zt >= -14) & (zt <= 14), axis=1)
        q_keys = np.zeros(len(W8), dtype=np.int64)
        zc = np.clip(zt + 16, 0, 63)
        for k in range(8):
            q_keys |= zc[:, k] << (6 * k)
        pos = np.minimum(np.searchsorted(b_sorted_keys, q_keys), 65535)
        hit = in_rng & (b_sorted_keys[pos] == q_keys)
        Q_e8 = np.empty_like(W8)
        Q_e8[hit] = lut_ball[b_sort[pos[hit]]]
        if np.any(~hit):
            wm = W8[~hit]
            sc_m = shell_n2[None, :] - 2.0 * (wm @ shell_b.T)
            Q_e8[~hit] = shell_b[np.argmin(sc_m, axis=1)]
        Q_e8_r = Q_e8.reshape(256, 1024)
        bv = np.sum(W * Q_e8_r, axis=1, keepdims=True) / np.sum(Q_e8_r ** 2, axis=1, keepdims=True)
        cand_mse = float(np.mean(np.sum((W - bv * Q_e8_r) ** 2, axis=1)))
        if cand_mse < mse_e8_ball:
            mse_e8_ball = cand_mse

    require(mse_600 < mse_q2 < mse_tern, "600-cell 2bpw must beat scalar Q2 and ternary")
    require(mse_e8_ball < mse_600, "8D E8 65,536-ball must beat 4D 600-cell at 2.00 bpw")

    return {
        "e8_shaping_constants": {
            "G_E8_exact": "929/12960",
            "G_Z8_exact": "1/12",
            "equal_rate_mse_ratio_exact": "929/1080",
            "equal_rate_mse_saving_pct": round(float(1 - eq_ratio) * 100.0, 6),
            "ternary_to_2bit_rate_factor_exact": "9/16",
            "combined_2bit_mse_ratio_exact": "929/1920",
            "combined_2bit_mse_saving_pct": round(float(1 - comb_ratio) * 100.0, 6),
        },
        "scale2_exact_byte_audit": {
            "core_6block_weights": w_by_cat["core"],
            "h1_memory_weights": w_by_cat["memory"],
            "h8_woodbury_weights": w_by_cat["woodbury"],
            "total_quantized_weights": total_w,
            "total_quantized_rows": total_rows,
            "fp32_row_scale_bytes": row_scales_b,
            "five_trit_row_tail_padding_waste_bytes": row_tail_waste_5trit_b,
            "hone0_ternary_core_bytes": ternary_core_total_b,
            "hone0_ternary_core_mib": round(ternary_core_total_b / 1048576.0, 6),
            "two_bit_unpadded_core_bytes": two_bit_unpadded_core_b,
            "two_bit_unpadded_core_mib": round(two_bit_unpadded_core_b / 1048576.0, 6),
            "two_bit_matched_5trit_envelope_core_bytes": two_bit_matched_5trit_env_b,
            "two_bit_matched_5trit_envelope_core_mib": round(two_bit_matched_5trit_env_b / 1048576.0, 6),
            "two_bit_unpadded_full_4bit_emb_bytes": two_bit_unpadded_core_b + int4_emb_b + aux_b,
            "two_bit_unpadded_full_4bit_emb_mib": round((two_bit_unpadded_core_b + int4_emb_b + aux_b) / 1048576.0, 6),
            "two_bit_matched_envelope_full_4bit_emb_bytes": two_bit_matched_5trit_env_b + int4_emb_b + aux_b,
            "two_bit_matched_envelope_full_4bit_emb_mib": round((two_bit_matched_5trit_env_b + int4_emb_b + aux_b) / 1048576.0, 6),
            "hone0_v2_isobyte_32k_mem_2bit_core_bytes": v2_isobyte_core_b,
            "hone0_v2_isobyte_32k_mem_2bit_core_mib": round(v2_isobyte_core_b / 1048576.0, 6),
        },
        "finite_rate_1024d_spherical_row_mse": {
            "hone0_ternary_1p60bpw_mse": round(mse_tern, 6),
            "hone0_ternary_zero_weight_pct": round(tern_zero_pct, 2),
            "scalar_lloyd_max_q2_2p00bpw_mse": round(mse_q2, 6),
            "cell600_128_1b_gain_2p00bpw_1kib_l1_mse": round(mse_600, 6),
            "cell600_vs_ternary_mse_delta_pct": round((mse_600 / mse_tern - 1.0) * 100.0, 2),
            "cell600_vs_scalar_q2_mse_delta_pct": round((mse_600 / mse_q2 - 1.0) * 100.0, 2),
            "e8_ball_65536_2p00bpw_mse": round(mse_e8_ball, 6),
            "e8_ball_vs_ternary_mse_delta_pct": round((mse_e8_ball / mse_tern - 1.0) * 100.0, 2),
            "e8_ball_vs_scalar_q2_mse_delta_pct": round((mse_e8_ball / mse_q2 - 1.0) * 100.0, 2),
        },
    }


def run_oracle() -> Dict[str, Any]:
    alg = verify_exact_algebraic_s3_theorems()

    d4 = build_d4_roots()
    d4s = build_d4_dual_roots()
    f4_48 = np.vstack([d4, d4s])
    z4_w3 = build_z4_weight3_shell()
    s3_96 = build_d4_shell3()
    c600 = build_600_cell()
    c600_128 = build_600cell_128()

    codebook_table = []
    for name, cb in [
        ("D4_Shell1_24", d4),
        ("D4_Dual_24", d4s),
        ("F4_D4_union_D4star_48", f4_48),
        ("Projective_Ternary_80", np.vstack([f4_48, z4_w3])),
        ("Snub_24_cell_96", c600[24:]),
        ("Regular_600_cell_120", c600),
        ("600_cell_plus_8_holes_128", c600_128),
        ("Nested_D4_Shells_1_2_3_144", np.vstack([f4_48, s3_96])),
    ]:
        mc2, n_fac = exact_hull_minimax(cb)
        codebook_table.append({
            "name": name,
            "cardinality": int(len(cb)),
            "antipodal_pairs": int(len(cb) // 2),
            "bpw": round(math.log2(len(cb)) / 4.0, 4),
            "global_minimax_cos2": round(mc2, 10),
            "dual_polytope_facets": n_fac,
        })

    # Cross-check ConvexHull against exact algebraic values to 1e-10
    f4_hull = next(x["global_minimax_cos2"] for x in codebook_table if x["cardinality"] == 48)
    c600_hull = next(x["global_minimax_cos2"] for x in codebook_table if x["cardinality"] == 120)
    require(abs(f4_hull - alg["f4_global_minimax_float"]) < 1e-9, "F4 hull vs Q(sqrt(2)) mismatch")
    require(abs(c600_hull - alg["cell600_global_minimax_float"]) < 1e-9, "600-cell hull vs Q(sqrt(5)) mismatch")

    lower_bounds = {
        "target_0p81": cap_and_coxeter_lower_bounds_s3(0.81),
        "target_0p85": cap_and_coxeter_lower_bounds_s3(0.85),
        "target_600cell_exact": cap_and_coxeter_lower_bounds_s3((7.0 + 3.0 * math.sqrt(5.0)) / 16.0),
    }
    c600_lb = lower_bounds["target_600cell_exact"]
    require(
        c600_lb["coxeter_simplex_cert_lb_C"] <= 120.0 <= c600_lb["coxeter_simplex_cert_ub_C"],
        "Certified Coxeter bracket must enclose 120.0 at the 600-cell target",
    )
    require(
        c600_lb["coxeter_antipodal_min_C"] == 120,
        f"600-cell antipodal lower bound must equal 120 at saturation, got {c600_lb['coxeter_antipodal_min_C']}",
    )

    e8_and_bytes = audit_scale2_footprints_and_e8()

    payload = {
        "status": "PASS",
        "algebraic_s3_certificates": alg,
        "s3_covering_lower_bounds": lower_bounds,
        "s3_codebook_minimax_table": codebook_table,
        **e8_and_bytes,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["certificate_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact S^3 sphere-covering & Scale-2 E8 footprint oracle.")
    ap.add_argument("--write-json", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    res = run_oracle()
    out_txt = json.dumps(res, indent=2, sort_keys=True)
    print(out_txt)
    if args.write_json:
        p = Path(args.write_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(out_txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
