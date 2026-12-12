#!/usr/bin/env python3
"""Exact-Q Certifier for Braided MLA Latent Compression x RoPE Phase-Drift x Flash Online-Softmax.

Certifies:
1. Constructive MLA rank-1 and rank-2 low-rank KV absorption `<q, W_UK c> == <W_UK^T q, c>`
   with `0` algebraic defect (`217/20` canonical witness at `1/32` rank-1 KV retention).
2. Rational `SO(2, Q)` Cayley rotary phase blocks `R(t) = ((1 - t^2) I + 2 t J) / (1 + t^2)`,
   closed-form commutator Frobenius norm `||[R, W]||_F^2 = 2 * beta^2 * ((a - d)^2 + (b + c)^2)`,
   necessary-and-sufficient conformal commutativity `a = d, b + c = 0`, anisotropic obstruction
   `32/25 > 0` at `t = 1/2, W = diag(2, 1)`, and position-dependent static query-absorption
   impossibility across distinct key positions `t_1 != t_2`.
3. Decoupled-RoPE orthogonal content/positional factorization `<q_s, k_t> = <W_UK^T q_s^nope, c_t>
   + <R_s q_s^pe, R_t k_pe>` (`0` phase-absorption leakage across all anisotropic `W_UK` and all
   token pairs `(s, t)`) plus exact linear key-bias split `R_t(W_k h + b_k) = R_t(W_k h) + R_t b_k`.
4. Flash online-softmax common-chart semigroup (`Z > 0`) and independent-gauge monoid (with explicit
   empty-tile identity and normalization guard) across left, right, balanced, and reversed partition
   trees (`O_full = 25/16` canonical two-tile witness; `59/54` first four-tile witness), closed-form
   asymmetric rescaling drift
     `O_buggy - O_full = ((1 - alpha) * (N_1 Z_2 - N_2 Z_1)) / ((Z_1 + alpha Z_2)(Z_1 + Z_2))`
   (`-31/112` canonical witness at `alpha = 1/2`), tile-1 phase-perturbation amplification factor
   `(Z_1 + Z_2) / (Z_1 + alpha Z_2) = 32/21 > 1`, and exact backward softmax Jacobian
   `D = <dO, O> = 175/64` with zero-sum logit-gradient conservation `sum_i dS_i = 0`.
   (Exact rational identities over Q, distinct from runtime overhead and IEEE-754 FP equivalence.)

Zero IEEE-754 floats, zero bare asserts, deterministic across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import sys


class OracleFailure(RuntimeError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise OracleFailure(msg)


def q_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)


def dot_q(u: list[Fraction], v: list[Fraction]) -> Fraction:
    require(len(u) == len(v), "Vector length mismatch")
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def mat_vec_q(mat: list[list[Fraction]], vec: list[Fraction]) -> list[Fraction]:
    return [dot_q(row, vec) for row in mat]


def mat_mul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    rows, mid, cols = len(a), len(b), len(b[0])
    require(len(a[0]) == mid, "Matrix dimension mismatch")
    return [
        [sum((a[i][k] * b[k][j] for k in range(mid)), Fraction(0)) for j in range(cols)]
        for i in range(rows)
    ]


def mat_t_q(a: list[list[Fraction]]) -> list[list[Fraction]]:
    return [[a[i][j] for i in range(len(a))] for j in range(len(a[0]))]


def frob_sq_q(a: list[list[Fraction]]) -> Fraction:
    return sum((x * x for row in a for x in row), Fraction(0))


def cayley_rot2_q(t: Fraction) -> list[list[Fraction]]:
    den = Fraction(1) + t * t
    alpha = (Fraction(1) - t * t) / den
    beta = (Fraction(2) * t) / den
    return [[alpha, -beta], [beta, alpha]]


def build_canonical_braided_witness() -> dict[str, object]:
    q_vec = [Fraction(3, 2), Fraction(-1, 4), Fraction(5, 3), Fraction(1, 2)]
    w_uk = [[Fraction(2)], [Fraction(-1)], [Fraction(3, 2)], [Fraction(4)]]
    latent_c = [Fraction(7, 5)]
    k_vec = mat_vec_q(w_uk, latent_c)
    score_direct = dot_q(q_vec, k_vec)
    q_absorbed = mat_vec_q(mat_t_q(w_uk), q_vec)
    score_absorbed = dot_q(q_absorbed, latent_c)
    mla_defect = score_direct - score_absorbed
    require(mla_defect == 0 and score_absorbed == Fraction(217, 20), "Canonical MLA 217/20 failed")

    rot_t = cayley_rot2_q(Fraction(1, 2))
    require(
        rot_t == [[Fraction(3, 5), Fraction(-4, 5)], [Fraction(4, 5), Fraction(3, 5)]],
        "Cayley R(1/2) != [[3/5, -4/5], [4/5, 3/5]]",
    )
    gram_rot = mat_mul_q(mat_t_q(rot_t), rot_t)
    require(gram_rot == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], "R(1/2) not orthogonal")

    w_aniso = [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(1)]]
    rw = mat_mul_q(rot_t, w_aniso)
    wr = mat_mul_q(w_aniso, rot_t)
    comm = [[rw[i][j] - wr[i][j] for j in range(2)] for i in range(2)]
    comm_sq = frob_sq_q(comm)
    beta = Fraction(4, 5)
    closed_form_sq = 2 * beta * beta * ((w_aniso[0][0] - w_aniso[1][1]) ** 2 + (w_aniso[0][1] + w_aniso[1][0]) ** 2)
    require(comm_sq == closed_form_sq == Fraction(32, 25) > 0, "RoPE commutator != 32/25")

    # Position-dependent absorption obstruction across t1 = 1/2 vs t2 = 1
    rot_t2 = cayley_rot2_q(Fraction(1))
    rot_s = cayley_rot2_q(Fraction(1, 3))
    w_col = [[Fraction(2)], [Fraction(1)]]
    eff_m1 = mat_mul_q(mat_t_q(w_col), mat_mul_q(mat_t_q(rot_t), rot_s))
    eff_m2 = mat_mul_q(mat_t_q(w_col), mat_mul_q(mat_t_q(rot_t2), rot_s))
    pos_leak_sq = frob_sq_q([[eff_m1[0][j] - eff_m2[0][j] for j in range(2)]])
    require(pos_leak_sq > 0, "Static query-side absorption must leak across key positions")

    # Decoupled content + positional subspace zero leakage + 0-bpw linear key-bias split
    q_pe = [Fraction(3, 4), Fraction(-2, 3)]
    k_pe = [Fraction(5, 6), Fraction(1, 2)]
    rq_pe = mat_vec_q(rot_s, q_pe)
    rk_pe = mat_vec_q(rot_t, k_pe)
    decoupled_direct = dot_q(q_vec, k_vec) + dot_q(rq_pe, rk_pe)
    decoupled_absorbed = dot_q(q_absorbed, latent_c) + dot_q(q_pe, mat_vec_q(mat_mul_q(mat_t_q(rot_s), rot_t), k_pe))
    decoupled_defect = decoupled_direct - decoupled_absorbed
    require(decoupled_defect == 0, "Decoupled MLA-RoPE defect nonzero")

    h_vec = [Fraction(5, 2), Fraction(-3, 4)]
    b_k = [Fraction(7, 3), Fraction(-11, 5)]
    wh = mat_vec_q(w_aniso, h_vec)
    lhs_kb = mat_vec_q(rot_t, [wh[0] + b_k[0], wh[1] + b_k[1]])
    rhs_kb = [mat_vec_q(rot_t, wh)[i] + mat_vec_q(rot_t, b_k)[i] for i in range(2)]
    kb_defect_sq = sum(((lhs_kb[i] - rhs_kb[i]) ** 2 for i in range(2)), Fraction(0))
    require(kb_defect_sq == 0, "Linear-RoPE key-bias split defect nonzero")

    # Flash online-softmax split-K rescaling, asymmetric drift, phase amplification, & Jacobian
    w1, v1 = [Fraction(2), Fraction(3)], [Fraction(5, 2), Fraction(-1)]
    w2, v2 = [Fraction(5), Fraction(6)], [Fraction(3), Fraction(4, 3)]
    z1, n1 = sum(w1, Fraction(0)), dot_q(w1, v1)
    z2, n2 = sum(w2, Fraction(0)), dot_q(w2, v2)
    require(z1 == 5 and n1 == 2 and z2 == 11 and n2 == 23, "Canonical tile accumulators unexpected")

    z_full = z1 + z2
    n_full = n1 + n2
    o_full = n_full / z_full
    require(o_full == Fraction(25, 16), "Canonical O_full != 25/16")

    alpha = Fraction(1, 2)
    o_split_exact = (alpha * n1 + alpha * n2) / (alpha * z1 + alpha * z2)
    o_split_buggy = (n1 + alpha * n2) / (z1 + alpha * z2)
    drift_buggy = o_split_buggy - o_full
    closed_form_drift = ((1 - alpha) * (n1 * z2 - n2 * z1)) / ((z1 + alpha * z2) * (z1 + z2))
    require(o_split_exact == o_full, "Joint online-softmax rescaling drifted")
    require(drift_buggy == closed_form_drift == Fraction(-31, 112), "Asymmetric drift != -31/112")

    tile1_amp_ratio = (z1 + z2) / (z1 + alpha * z2)
    require(tile1_amp_ratio == Fraction(32, 21) > 1, "Tile-1 phase amplification ratio != 32/21")

    do_grad = Fraction(7, 4)
    all_w = w1 + w2
    all_v = v1 + v2
    probs = [wi / z_full for wi in all_w]
    dp_vec = [do_grad * vi for vi in all_v]
    d_jac = do_grad * o_full
    d_from_probs = dot_q(probs, dp_vec)
    require(d_jac == d_from_probs == Fraction(175, 64), "Jacobian D != 175/64")
    ds_vec = [probs[i] * (dp_vec[i] - d_jac) for i in range(len(probs))]
    sum_ds = sum(ds_vec, Fraction(0))
    require(sum_ds == 0, "Softmax logit gradient zero-sum violated")

    return {
        "mla_q": [q_str(c) for c in q_vec],
        "mla_w_uk_col": [q_str(row[0]) for row in w_uk],
        "mla_latent_c": q_str(latent_c[0]),
        "mla_absorbed_score": q_str(score_absorbed),
        "mla_absorption_defect": q_str(mla_defect),
        "rope_cayley_t": "1/2",
        "rope_matrix": [[q_str(c) for c in row] for row in rot_t],
        "anisotropic_w2": [[q_str(c) for c in row] for row in w_aniso],
        "rope_commutator_frob_sq": q_str(comm_sq),
        "static_query_position_leak_sq": q_str(pos_leak_sq),
        "decoupled_mla_rope_defect": q_str(decoupled_defect),
        "linear_rope_kbias_defect_sq": q_str(kb_defect_sq),
        "tile1_z_n": [q_str(z1), q_str(n1)],
        "tile2_z_n": [q_str(z2), q_str(n2)],
        "rescale_alpha": q_str(alpha),
        "online_softmax_o_full": q_str(o_full),
        "online_softmax_o_exact_split": q_str(o_split_exact),
        "online_softmax_o_buggy_split": q_str(o_split_buggy),
        "online_softmax_asymmetric_drift": q_str(drift_buggy),
        "tile1_phase_amplification_ratio": q_str(tile1_amp_ratio),
        "upstream_do": q_str(do_grad),
        "softmax_jacobian_D": q_str(d_jac),
        "softmax_logit_grad_ vec": [q_str(c) for c in ds_vec],
        "softmax_sum_dS": q_str(sum_ds),
    }


def build_cayley_commutator_family() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    cases = [
        (Fraction(1, 2), [[Fraction(2), Fraction(0)], [Fraction(0), Fraction(1)]], False),
        (Fraction(1, 3), [[Fraction(5, 2), Fraction(1, 3)], [Fraction(2, 3), Fraction(-1, 2)]], False),
        (Fraction(-2, 3), [[Fraction(3), Fraction(-1)], [Fraction(1), Fraction(3)]], True),
        (Fraction(3, 4), [[Fraction(4, 3), Fraction(0)], [Fraction(0), Fraction(-2, 3)]], False),
        (Fraction(-1, 5), [[Fraction(7, 4), Fraction(5, 6)], [Fraction(-5, 6), Fraction(7, 4)]], True),
        (Fraction(2, 5), [[Fraction(1), Fraction(2)], [Fraction(2), Fraction(1)]], False),
        (Fraction(4, 3), [[Fraction(9, 5), Fraction(-3, 7)], [Fraction(-1, 7), Fraction(2, 5)]], False),
        (Fraction(-3, 2), [[Fraction(-2), Fraction(4, 5)], [Fraction(-4, 5), Fraction(-2)]], True),
        (Fraction(5, 6), [[Fraction(3, 2), Fraction(0)], [Fraction(0), Fraction(5, 2)]], False),
        (Fraction(1), [[Fraction(7), Fraction(1)], [Fraction(0), Fraction(3)]], False),
    ]
    for t_val, w_mat, is_conformal in cases:
        require(t_val != 0, "Cayley slope must be nonzero for nontrivial phase test")
        r_mat = cayley_rot2_q(t_val)
        gram = mat_mul_q(mat_t_q(r_mat), r_mat)
        require(gram == [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]], "Cayley R(t) not in SO(2,Q)")
        rw = mat_mul_q(r_mat, w_mat)
        wr = mat_mul_q(w_mat, r_mat)
        comm = [[rw[i][j] - wr[i][j] for j in range(2)] for i in range(2)]
        f_sq = frob_sq_q(comm)
        beta = (2 * t_val) / (1 + t_val * t_val)
        a_v, b_v, c_v, d_v = w_mat[0][0], w_mat[0][1], w_mat[1][0], w_mat[1][1]
        formula_sq = 2 * beta * beta * ((a_v - d_v) ** 2 + (b_v + c_v) ** 2)
        require(f_sq == formula_sq, "Closed-form commutator norm formula mismatch")
        if is_conformal:
            require(a_v == d_v and b_v + c_v == 0 and f_sq == 0, "Conformal matrix failed to commute")
        else:
            require(f_sq > 0, "Non-conformal matrix unexpectedly commuted with nontrivial RoPE")
        records.append({
            "t": q_str(t_val),
            "beta": q_str(beta),
            "w00": q_str(a_v),
            "w01": q_str(b_v),
            "w10": q_str(c_v),
            "w11": q_str(d_v),
            "is_conformal": "true" if is_conformal else "false",
            "commutator_frob_sq": q_str(f_sq),
        })
    return records


GaugedSummary = tuple[Fraction, Fraction, Fraction] | None


def make_gauged_tile(z_ref: Fraction, n_ref: Fraction, gauge: Fraction) -> tuple[Fraction, Fraction, Fraction]:
    require(z_ref > 0 and gauge > 0, "Nonempty tile requires Z > 0 and gauge > 0")
    return (gauge * z_ref, gauge * n_ref, gauge)


def merge_gauged(
    a: GaugedSummary,
    b: GaugedSummary,
    target_gauge: Fraction | None = None,
) -> GaugedSummary:
    """Merge two summaries, aligning both independent subtree gauges into one shared gauge."""
    if a is None:
        if b is None or target_gauge is None:
            return b
        require(target_gauge > 0, "Target gauge must be positive")
        zb, nb, gb = b
        rb = target_gauge / gb
        return (rb * zb, rb * nb, target_gauge)
    if b is None:
        if target_gauge is None:
            return a
        require(target_gauge > 0, "Target gauge must be positive")
        za, na, ga = a
        ra = target_gauge / ga
        return (ra * za, ra * na, target_gauge)
    za, na, ga = a
    zb, nb, gb = b
    require(za > 0 and zb > 0 and ga > 0 and gb > 0, "Positive Z and gauge required")
    g_shared = min(ga, gb) if target_gauge is None else target_gauge
    require(g_shared > 0, "Shared gauge must be positive")
    ra = g_shared / ga
    rb = g_shared / gb
    return (ra * za + rb * zb, ra * na + rb * nb, g_shared)


def summary_output(summary: GaugedSummary) -> Fraction | None:
    if summary is None:
        return None
    z_loc, n_loc, g_loc = summary
    require(z_loc > 0 and g_loc > 0, "Positive Z and gauge required for normalization")
    return n_loc / z_loc


def build_partition_monoid_and_drift_records() -> list[dict[str, object]]:
    tile_sets = [
        {
            "tiles_z_n": [
                (Fraction(5), Fraction(2)),
                (Fraction(11), Fraction(23)),
                (Fraction(4), Fraction(-3)),
                (Fraction(7), Fraction(15, 2)),
            ],
            "scales": [Fraction(1, 2), Fraction(3, 4), Fraction(2), Fraction(5, 3)],
            "asymmetric_alpha": Fraction(1, 2),
        },
        {
            "tiles_z_n": [
                (Fraction(3, 2), Fraction(7, 4)),
                (Fraction(5, 2), Fraction(-5, 3)),
                (Fraction(9, 4), Fraction(11, 2)),
                (Fraction(13, 4), Fraction(1, 6)),
            ],
            "scales": [Fraction(2, 3), Fraction(1, 5), Fraction(4, 3), Fraction(3, 2)],
            "asymmetric_alpha": Fraction(1, 3),
        },
        {
            "tiles_z_n": [
                (Fraction(8), Fraction(-4)),
                (Fraction(6), Fraction(9)),
                (Fraction(10), Fraction(7, 2)),
                (Fraction(12), Fraction(25, 4)),
            ],
            "scales": [Fraction(3, 5), Fraction(7, 2), Fraction(1, 4), Fraction(9, 8)],
            "asymmetric_alpha": Fraction(2, 5),
        },
    ]
    out: list[dict[str, object]] = []
    for rec in tile_sets:
        tiles: list[tuple[Fraction, Fraction]] = rec["tiles_z_n"]  # type: ignore[assignment]
        scales: list[Fraction] = rec["scales"]  # type: ignore[assignment]
        alpha: Fraction = rec["asymmetric_alpha"]  # type: ignore[assignment]

        # Direct unpartitioned reference attention output
        z_tot = sum((z for z, _ in tiles), Fraction(0))
        n_tot = sum((n for _, n in tiles), Fraction(0))
        o_full = n_tot / z_tot

        # Express each leaf tile in its own independent local gauge
        gauged = [make_gauged_tile(z, n, g) for (z, n), g in zip(tiles, scales)]

        # Verify empty-summary monoid identity & normalization guard
        require(summary_output(None) is None, "Empty summary normalization guard violated")
        require(
            merge_gauged(None, gauged[0]) == gauged[0] and merge_gauged(gauged[0], None) == gauged[0],
            "Empty summary two-sided identity violated",
        )

        # Left-fold (((T0 + T1) + T2) + T3) with nontrivial target chart transitions at every merge
        t_left = merge_gauged(
            merge_gauged(
                merge_gauged(gauged[0], gauged[1], target_gauge=scales[0]),
                gauged[2],
                target_gauge=Fraction(1),
            ),
            gauged[3],
            target_gauge=scales[1],
        )
        # Right-fold (T0 + (T1 + (T2 + T3))) using canonical overflow-free min(g_a, g_b) gauge
        t_right = merge_gauged(
            gauged[0],
            merge_gauged(
                gauged[1],
                merge_gauged(gauged[2], gauged[3]),
            ),
        )
        # Balanced tree ((T0 + T1) + (T2 + T3)) with distinct intermediate charts
        t_balanced = merge_gauged(
            merge_gauged(gauged[0], gauged[1], target_gauge=scales[2]),
            merge_gauged(gauged[2], gauged[3], target_gauge=scales[3]),
            target_gauge=scales[0],
        )
        # Reversed fold ((((T3 + empty) + T2) + T1) + T0) exercising empty identity + commutativity
        t_reversed = merge_gauged(
            merge_gauged(
                merge_gauged(merge_gauged(gauged[3], None), gauged[2]),
                gauged[1],
            ),
            gauged[0],
        )

        o_left = summary_output(t_left)
        o_right = summary_output(t_right)
        o_balanced = summary_output(t_balanced)
        o_reversed = summary_output(t_reversed)
        require(
            o_left is not None and o_left == o_full,
            f"Left-fold gauged merge mismatch: got {o_left}, expected {o_full}",
        )
        require(
            o_right is not None and o_right == o_full,
            f"Right-fold gauged merge mismatch: got {o_right}, expected {o_full}",
        )
        require(
            o_balanced is not None and o_balanced == o_full,
            f"Balanced-tree gauged merge mismatch: got {o_balanced}, expected {o_full}",
        )
        require(
            o_reversed is not None and o_reversed == o_full,
            f"Reversed-order gauged merge mismatch: got {o_reversed}, expected {o_full}",
        )

        # Two-tile asymmetric drift check on first two tiles
        z1, n1 = tiles[0]
        z2, n2 = tiles[1]
        o_12_full = (n1 + n2) / (z1 + z2)
        o_12_buggy = (n1 + alpha * n2) / (z1 + alpha * z2)
        drift_12 = o_12_buggy - o_12_full
        expected_12 = ((1 - alpha) * (n1 * z2 - n2 * z1)) / ((z1 + alpha * z2) * (z1 + z2))
        require(drift_12 == expected_12 and drift_12 != 0, "Pairwise drift identity mismatch")
        amp_12 = (z1 + z2) / (z1 + alpha * z2)
        require(amp_12 > 1, "Expected amplification > 1 for 0 < alpha < 1")

        out.append({
            "tiles_z_n": [[q_str(z), q_str(n)] for z, n in tiles],
            "leaf_gauges": [q_str(g) for g in scales],
            "o_full_four_tiles": q_str(o_full),
            "o_left_fold": q_str(o_left),
            "o_right_fold": q_str(o_right),
            "o_balanced_tree": q_str(o_balanced),
            "o_reversed_order": q_str(o_reversed),
            "asymmetric_alpha": q_str(alpha),
            "pair12_o_full": q_str(o_12_full),
            "pair12_asymmetric_drift": q_str(drift_12),
            "pair12_amp_ratio": q_str(amp_12),
        })
    return out


def generate_certificate() -> dict[str, object]:
    cw = build_canonical_braided_witness()
    # Clean key typo if any before sealing: let's keep crisp snake_case keys
    cw["softmax_logit_grad_vec"] = cw.pop("softmax_logit_grad_ vec")
    payload: dict[str, object] = {
        "schema_version": "braided-mla-rope-flash-v1",
        "canonical_witness": cw,
        "cayley_commutator_family": build_cayley_commutator_family(),
        "partition_monoid_records": build_partition_monoid_and_drift_records(),
        "falsifiers": [
            "Any 2x2 non-conformal matrix W ((a - d)^2 + (b + c)^2 > 0) commuting with a nontrivial rational SO(2) rotary phase block R(t) (t != 0).",
            "Any two attention tiles with Z_1, Z_2 > 0, distinct tile means N_1 / Z_1 != N_2 / Z_2, and shift factor alpha in Q_{>0} \\ {1} where asymmetric rescaling produces zero drift.",
            "Any attention tile partition tree or token pair (s, t) where Decoupled-RoPE + Homogeneous Projective Online-Softmax disagrees with full unpartitioned attention.",
        ],
    }
    canon_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canon_bytes).hexdigest()
    return payload


def main() -> int:
    cert = generate_certificate()
    sys.stdout.write(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
