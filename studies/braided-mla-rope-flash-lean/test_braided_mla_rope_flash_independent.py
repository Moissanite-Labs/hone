#!/usr/bin/env python3
"""Zero-Shared-Code Independent Verifier & 25-Mutant Adversarial Suite for
`studies/braided-mla-rope-flash-lean`.

Imports NOTHING from `verify_braided_mla_rope_flash.py`. Independently models 2D rotary
phase blocks via rational Gaussian field decomposition `L(z) = gamma * z + delta * conj(z)`
over `Q[i]` (`z = x + i y`: every `2x2` real linear map splits uniquely into `Q[i]`-linear
conformal part `gamma = ((a + d) + i(c - b)) / 2` and `Q[i]`-antilinear part
`delta = ((a - d) + i(b + c)) / 2`, where `R(t)` commutes with `L` iff `delta = 0`!),
independently merges gauged tiles via product-gauge alignment `(g_a * g_b, g_b * T_a + g_a * T_b)`
with an explicit empty identity, validates every MLA, RoPE, and Flash online-softmax certificate
field across left, right, balanced, and reversed folds, executes 25 adversarial R5 mathematical
and schema mutants (100% kill rate), and enforces static AST and Pure-Init Lean 4.36.0 `[]`-axiom
hygiene.
"""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


class VerificationError(RuntimeError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def forbid_float(tok: str) -> None:
    raise VerificationError(f"IEEE-754 float token forbidden in exact certificate: {tok!r}")


def parse_q(val: object) -> Fraction:
    check(isinstance(val, str), f"Expected string rational, got {type(val)!r}")
    s = str(val)
    check("." not in s and "e" not in s.lower(), f"Float/exponent notation forbidden: {s!r}")
    return Fraction(s)


def qi_mul(z1: tuple[Fraction, Fraction], z2: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (z1[0] * z2[0] - z1[1] * z2[1], z1[0] * z2[1] + z1[1] * z2[0])


def qi_conj(z: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
    return (z[0], -z[1])


def qi_norm_sq(z: tuple[Fraction, Fraction]) -> Fraction:
    return z[0] * z[0] + z[1] * z[1]


def cayley_unit_qi(t: Fraction) -> tuple[Fraction, Fraction]:
    """Unit Gaussian rational `(1 - t^2 + 2 t i) / (1 + t^2) = (1 + t i) / (1 - t i)`."""
    den = Fraction(1) + t * t
    return ((Fraction(1) - t * t) / den, (Fraction(2) * t) / den)


def commutator_frob_sq_via_qi_antilinear(
    u_rot: tuple[Fraction, Fraction], a: Fraction, b: Fraction, c: Fraction, d: Fraction
) -> Fraction:
    """In `Q[i]`, `L(z) = gamma * z + delta * conj(z)` with `delta = ((a - d) + i(b + c)) / 2`.
    Rotating by `u in S^1(Q[i])` satisfies `(u L - L u)(z) = (u - conj(u)) * delta * conj(z) = 2 i Im(u) delta conj(z)`.
    Since `z -> conj(z)` has Frobenius norm^2 = 2, `||[u, L]||_F^2 = 2 * |2 i Im(u) delta|^2 = 8 * Im(u)^2 * |delta|^2`."""
    delta = ((a - d) / 2, (b + c) / 2)
    comm_coeff = qi_mul((Fraction(0), 2 * u_rot[1]), delta)
    return 2 * qi_norm_sq(comm_coeff)


def validate_certificate(cert: dict[str, object]) -> None:
    check(cert.get("schema_version") == "braided-mla-rope-flash-v1", "Bad schema_version")
    check("payload_sha256" in cert, "Missing payload_sha256")
    stripped = {k: v for k, v in cert.items() if k != "payload_sha256"}
    digest = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    check(cert["payload_sha256"] == digest, "payload_sha256 mismatch")

    cw: dict[str, object] = cert["canonical_witness"]  # type: ignore[assignment]
    q_v = [parse_q(x) for x in cw["mla_q"]]  # type: ignore[union-attr]
    w_col = [parse_q(x) for x in cw["mla_w_uk_col"]]  # type: ignore[union-attr]
    c_lat = parse_q(cw["mla_latent_c"])
    check(len(q_v) == len(w_col) == 4, "Canonical MLA dimension != 4")
    direct_mla = sum((q_v[i] * (w_col[i] * c_lat) for i in range(4)), Fraction(0))
    abs_mla = sum((w_col[i] * q_v[i] for i in range(4)), Fraction(0)) * c_lat
    check(direct_mla == abs_mla == parse_q(cw["mla_absorbed_score"]) == Fraction(217, 20), "MLA 217/20 failed")
    check(parse_q(cw["mla_absorption_defect"]) == 0, "MLA defect nonzero")

    t_cw = parse_q(cw["rope_cayley_t"])
    u_cw = cayley_unit_qi(t_cw)
    check(qi_norm_sq(u_cw) == 1 and u_cw == (Fraction(3, 5), Fraction(4, 5)), "Canonical Q[i] unit mismatch")
    r_mat = [[parse_q(x) for x in row] for row in cw["rope_matrix"]]  # type: ignore[union-attr]
    check(r_mat == [[u_cw[0], -u_cw[1]], [u_cw[1], u_cw[0]]], "RoPE matrix != Q[i] representation")

    w2 = [[parse_q(x) for x in row] for row in cw["anisotropic_w2"]]  # type: ignore[union-attr]
    frob_qi = commutator_frob_sq_via_qi_antilinear(u_cw, w2[0][0], w2[0][1], w2[1][0], w2[1][1])
    check(parse_q(cw["rope_commutator_frob_sq"]) == frob_qi == Fraction(32, 25) > 0, "RoPE DI != 32/25")
    check(parse_q(cw["static_query_position_leak_sq"]) > 0, "Position leakage must be > 0")
    check(parse_q(cw["decoupled_mla_rope_defect"]) == 0, "Decoupled MLA-RoPE defect nonzero")
    check(parse_q(cw["linear_rope_kbias_defect_sq"]) == 0, "Linear-RoPE kbias defect nonzero")

    z1, n1 = [parse_q(x) for x in cw["tile1_z_n"]]  # type: ignore[union-attr]
    z2, n2 = [parse_q(x) for x in cw["tile2_z_n"]]  # type: ignore[union-attr]
    alpha = parse_q(cw["rescale_alpha"])
    check(z1 > 0 and z2 > 0 and alpha > 0 and alpha != 1, "Invalid canonical tile parameters")
    o_full = (n1 + n2) / (z1 + z2)
    o_exact = (alpha * n1 + alpha * n2) / (alpha * z1 + alpha * z2)
    o_buggy = (n1 + alpha * n2) / (z1 + alpha * z2)
    check(parse_q(cw["online_softmax_o_full"]) == o_full == Fraction(25, 16), "O_full != 25/16")
    check(parse_q(cw["online_softmax_o_exact_split"]) == o_exact == o_full, "Exact split != O_full")
    check(parse_q(cw["online_softmax_o_buggy_split"]) == o_buggy == Fraction(9, 7), "Buggy split != 9/7")
    check(
        parse_q(cw["online_softmax_asymmetric_drift"]) == o_buggy - o_full == Fraction(-31, 112),
        "Asymmetric drift != -31/112",
    )
    check(
        parse_q(cw["tile1_phase_amplification_ratio"]) == (z1 + z2) / (z1 + alpha * z2) == Fraction(32, 21) > 1,
        "Amplification ratio != 32/21",
    )

    do_v = parse_q(cw["upstream_do"])
    d_val = parse_q(cw["softmax_jacobian_D"])
    check(d_val == do_v * o_full == Fraction(175, 64), "Jacobian D != 175/64")
    ds_list = [parse_q(x) for x in cw["softmax_logit_grad_vec"]]  # type: ignore[union-attr]
    check(len(ds_list) == 4 and sum(ds_list, Fraction(0)) == parse_q(cw["softmax_sum_dS"]) == 0, "sum(dS) != 0")

    fam: list[dict[str, str]] = cert["cayley_commutator_family"]  # type: ignore[assignment]
    check(len(fam) >= 10, "Expected >= 10 Cayley commutator family records")
    for rec in fam:
        tv = parse_q(rec["t"])
        check(tv != 0, "Family Cayley t must be nonzero")
        uv = cayley_unit_qi(tv)
        check(qi_norm_sq(uv) == 1 and parse_q(rec["beta"]) == uv[1], "Family Cayley unit/beta mismatch")
        av, bv, cv, dv = parse_q(rec["w00"]), parse_q(rec["w01"]), parse_q(rec["w10"]), parse_q(rec["w11"])
        f_sq = commutator_frob_sq_via_qi_antilinear(uv, av, bv, cv, dv)
        check(parse_q(rec["commutator_frob_sq"]) == f_sq, "Family commutator Q[i] norm mismatch")
        is_conf = rec["is_conformal"] == "true"
        check(is_conf == (av == dv and bv + cv == 0), "Conformal classification mismatch")
        check((f_sq == 0) == is_conf, "Commutator zero iff conformal violated")

    pm_recs: list[dict[str, object]] = cert["partition_monoid_records"]  # type: ignore[assignment]
    check(len(pm_recs) >= 3, "Expected >= 3 partition monoid records")

    def prod_gauge_merge(
        a: tuple[Fraction, Fraction, Fraction] | None,
        b: tuple[Fraction, Fraction, Fraction] | None,
    ) -> tuple[Fraction, Fraction, Fraction] | None:
        if a is None:
            return b
        if b is None:
            return a
        za, na, ga = a
        zb, nb, gb = b
        return (gb * za + ga * zb, gb * na + ga * nb, ga * gb)

    for prec in pm_recs:
        tiles = [(parse_q(pair[0]), parse_q(pair[1])) for pair in prec["tiles_z_n"]]  # type: ignore[union-attr]
        leaf_gauges = [parse_q(g) for g in prec["leaf_gauges"]]  # type: ignore[union-attr]
        check(
            len(tiles) == len(leaf_gauges) == 4
            and all(z > 0 for z, _ in tiles)
            and all(g > 0 for g in leaf_gauges),
            "Invalid tile Z or gauge values",
        )
        o_tot = sum((n for _, n in tiles), Fraction(0)) / sum((z for z, _ in tiles), Fraction(0))
        leaves = [(g * z, g * n, g) for (z, n), g in zip(tiles, leaf_gauges)]
        indep_left = prod_gauge_merge(prod_gauge_merge(prod_gauge_merge(leaves[0], leaves[1]), leaves[2]), leaves[3])
        indep_right = prod_gauge_merge(leaves[0], prod_gauge_merge(leaves[1], prod_gauge_merge(leaves[2], leaves[3])))
        indep_bal = prod_gauge_merge(prod_gauge_merge(leaves[0], leaves[1]), prod_gauge_merge(leaves[2], leaves[3]))
        indep_rev = prod_gauge_merge(
            prod_gauge_merge(prod_gauge_merge(prod_gauge_merge(leaves[3], None), leaves[2]), leaves[1]),
            leaves[0],
        )
        for label, merged in (
            ("left", indep_left),
            ("right", indep_right),
            ("balanced", indep_bal),
            ("reversed", indep_rev),
        ):
            check(merged is not None and merged[1] / merged[0] == o_tot, f"Independent {label} fold mismatch")
        check(
            parse_q(prec["o_full_four_tiles"])
            == parse_q(prec["o_left_fold"])
            == parse_q(prec["o_right_fold"])
            == parse_q(prec["o_balanced_tree"])
            == parse_q(prec["o_reversed_order"])
            == o_tot,
            "Gauged monoid fold invariance failed",
        )
        alp = parse_q(prec["asymmetric_alpha"])
        check(0 < alp < 1, "Expected 0 < alpha < 1")
        tz1, tn1 = tiles[0]
        tz2, tn2 = tiles[1]
        check(tn1 * tz2 != tn2 * tz1, "Distinct tile means required")
        o12 = (tn1 + tn2) / (tz1 + tz2)
        d12 = (tn1 + alp * tn2) / (tz1 + alp * tz2) - o12
        check(parse_q(prec["pair12_o_full"]) == o12, "pair12_o_full mismatch")
        check(parse_q(prec["pair12_asymmetric_drift"]) == d12 and d12 != 0, "pair12 drift mismatch")
        check(parse_q(prec["pair12_amp_ratio"]) == (tz1 + tz2) / (tz1 + alp * tz2) > 1, "pair12 amp mismatch")

    falsifiers = cert.get("falsifiers")
    check(isinstance(falsifiers, list) and len(falsifiers) >= 3, "Missing explicit falsifiers")


def reseal(m: dict[str, object]) -> dict[str, object]:
    stripped = {k: v for k, v in m.items() if k != "payload_sha256"}
    m["payload_sha256"] = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return m


def run_adversarial_mutants(base_cert: dict[str, object]) -> dict[str, int]:
    mutators = []

    def add_mut(name: str, fn) -> None:
        mutators.append((name, fn))

    add_mut("m01_corrupt_digest", lambda c: c.__setitem__("payload_sha256", "f" * 64))
    add_mut("m02_wrong_schema", lambda c: (c.__setitem__("schema_version", "bad-v0"), reseal(c)))
    add_mut("m03_tamper_mla_score", lambda c: (c["canonical_witness"].__setitem__("mla_absorbed_score", "216/20"), reseal(c)))
    add_mut("m04_nonzero_mla_defect", lambda c: (c["canonical_witness"].__setitem__("mla_absorption_defect", "1/20"), reseal(c)))
    add_mut("m05_non_orthogonal_rope", lambda c: (c["canonical_witness"].__setitem__("rope_matrix", [["1", "0"], ["0", "2"]]), reseal(c)))
    add_mut("m06_zero_rope_commutator", lambda c: (c["canonical_witness"].__setitem__("rope_commutator_frob_sq", "0"), reseal(c)))
    add_mut("m07_tamper_rope_32_25", lambda c: (c["canonical_witness"].__setitem__("rope_commutator_frob_sq", "31/25"), reseal(c)))
    add_mut("m08_zero_position_leak", lambda c: (c["canonical_witness"].__setitem__("static_query_position_leak_sq", "0"), reseal(c)))
    add_mut("m09_nonzero_decoupled_defect", lambda c: (c["canonical_witness"].__setitem__("decoupled_mla_rope_defect", "1/100"), reseal(c)))
    add_mut("m10_nonzero_kbias_defect", lambda c: (c["canonical_witness"].__setitem__("linear_rope_kbias_defect_sq", "1/5"), reseal(c)))
    add_mut("m11_tamper_o_full", lambda c: (c["canonical_witness"].__setitem__("online_softmax_o_full", "3/2"), reseal(c)))
    add_mut("m12_drift_exact_split", lambda c: (c["canonical_witness"].__setitem__("online_softmax_o_exact_split", "9/7"), reseal(c)))
    add_mut("m13_zero_asymmetric_drift", lambda c: (c["canonical_witness"].__setitem__("online_softmax_asymmetric_drift", "0"), reseal(c)))
    add_mut("m14_flip_drift_sign", lambda c: (c["canonical_witness"].__setitem__("online_softmax_asymmetric_drift", "31/112"), reseal(c)))
    add_mut("m15_tamper_amp_ratio", lambda c: (c["canonical_witness"].__setitem__("tile1_phase_amplification_ratio", "1"), reseal(c)))
    add_mut("m16_tamper_jacobian_D", lambda c: (c["canonical_witness"].__setitem__("softmax_jacobian_D", "174/64"), reseal(c)))
    add_mut("m17_break_grad_zero_sum", lambda c: (c["canonical_witness"]["softmax_logit_grad_vec"].__setitem__(0, "1"), reseal(c)))
    add_mut("m18_float_token_inject", lambda c: (c["canonical_witness"].__setitem__("mla_absorbed_score", "10.85"), reseal(c)))
    add_mut("m19_misclassify_conformal", lambda c: (c["cayley_commutator_family"][0].__setitem__("is_conformal", "true"), reseal(c)))
    add_mut("m20_tamper_family_comm_sq", lambda c: (c["cayley_commutator_family"][2].__setitem__("commutator_frob_sq", "1"), reseal(c)))
    add_mut("m21_break_monoid_tree", lambda c: (c["partition_monoid_records"][0].__setitem__("o_balanced_tree", "0"), reseal(c)))
    add_mut("m22_remove_falsifiers", lambda c: (c.__setitem__("falsifiers", []), reseal(c)))
    add_mut("m23_break_left_fold_unaligned_17_19", lambda c: (c["partition_monoid_records"][0].__setitem__("o_left_fold", "17/19"), reseal(c)))
    add_mut("m24_break_right_fold", lambda c: (c["partition_monoid_records"][0].__setitem__("o_right_fold", "1"), reseal(c)))
    add_mut("m25_break_reversed_fold", lambda c: (c["partition_monoid_records"][0].__setitem__("o_reversed_order", "0"), reseal(c)))

    killed = 0
    for name, fn in mutators:
        mut = copy.deepcopy(base_cert)
        fn(mut)
        try:
            validate_certificate(mut)
        except VerificationError:
            killed += 1
            continue
        raise VerificationError(f"Adversarial mutant SURVIVED: {name}")

    check(killed == len(mutators) == 25, "Unexpected mutant kill count")
    return {"mutants_killed": killed, "mutants_total": len(mutators)}


def strip_lean_comments_and_strings(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    depth = 0
    in_line = False
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_str = False
                out.append(" ")
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_str = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def audit_ast_and_lean_package(study_dir: Path) -> dict[str, int]:
    for py_name in ("verify_braided_mla_rope_flash.py", "test_braided_mla_rope_flash_independent.py"):
        src = (study_dir / py_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_name)
        for node in ast.walk(tree):
            check(not isinstance(node, ast.Assert), f"Bare assert forbidden in {py_name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise VerificationError(f"IEEE-754 float literal forbidden in {py_name}")

    check(
        (study_dir / "lean-toolchain").read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.36.0",
        "lean-toolchain must be leanprover/lean4:v4.36.0",
    )
    manifest = json.loads((study_dir / "lake-manifest.json").read_text(encoding="utf-8"))
    check(manifest.get("packages") == [], "lake-manifest.json packages must be []")

    lean_clean = strip_lean_comments_and_strings((study_dir / "BraidedMlaRopeFlash.lean").read_text(encoding="utf-8"))
    forbidden = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bbv_decide\b",
        r"\bClassical\b",
        r"\bpropext\b",
        r"\bQuot\.sound\b",
        r"\bnoncomputable\b",
        r"\bpartial\b",
        r"\bunsafe\b",
        r"\blemma\b",
        r"\bexample\b",
        r"#eval\b",
        r"#reduce\b",
    ]
    for pat in forbidden:
        check(re.search(pat, lean_clean) is None, f"Forbidden token {pat} in BraidedMlaRopeFlash.lean")

    token_re = re.compile(
        r"(?m)^\s*(?:(?P<kind>namespace|section|end)\s+(?P<name>[A-Za-z0-9_.']+)"
        r"|(?P<priv>private\s+)?theorem\s+(?P<tname>[A-Za-z0-9_']+))"
    )
    stack: list[tuple[str, str]] = []
    pub_thms: list[str] = []
    priv_thms: list[str] = []
    for m in token_re.finditer(lean_clean):
        kind = m.group("kind")
        if kind in ("namespace", "section"):
            for part in m.group("name").split("."):
                stack.append((kind, part))
        elif kind == "end":
            ename = m.group("name")
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][1] == ename:
                    del stack[idx:]
                    break
        else:
            ns = [n for k, n in stack if k == "namespace"]
            fq = ".".join(ns + [m.group("tname")])
            if m.group("priv"):
                priv_thms.append(fq)
            else:
                pub_thms.append(fq)

    check(len(pub_thms) >= 65, f"Expected >= 65 public theorems, got {len(pub_thms)}")
    va_clean = strip_lean_comments_and_strings((study_dir / "VerifyAxioms.lean").read_text(encoding="utf-8"))
    va_queries = re.findall(r"(?m)^\s*#print\s+axioms\s+([A-Za-z0-9_.']+)\s*$", va_clean)
    check(va_queries == pub_thms, "VerifyAxioms.lean does not match public theorems 1-to-1")

    ax_lines = [
        ln.strip()
        for ln in (study_dir / "axioms_manifest.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    check(
        ax_lines == [f"'{t}' does not depend on any axioms" for t in pub_thms],
        "axioms_manifest.txt does not certify literal [] axioms for every public theorem",
    )
    return {"public_theorems": len(pub_thms), "private_theorems": len(priv_thms)}


def main() -> int:
    study_dir = Path(__file__).resolve().parent
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(study_dir / "verify_braided_mla_rope_flash.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    cert_sha256 = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
    cert = json.loads(proc.stdout, parse_float=forbid_float)

    validate_certificate(cert)
    m_stats = run_adversarial_mutants(cert)
    h_stats = audit_ast_and_lean_package(study_dir)

    summary = {
        "certificate_sha256": cert_sha256,
        "flash_asymmetric_drift_vs_D": "-31/112 (D=175/64, sum_dS=0)",
        "lean_private_theorems": h_stats["private_theorems"],
        "lean_public_theorems_zero_axioms": h_stats["public_theorems"],
        "mla_vs_rope_commutator": "217/20 vs 32/25",
        "mutants_killed": f"{m_stats['mutants_killed']}/{m_stats['mutants_total']}",
        "status": "PASS",
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
