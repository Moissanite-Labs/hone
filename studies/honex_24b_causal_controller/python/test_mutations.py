"""Strict mutation-kill test suite for HoneX24 (>= 22 targeted mutants).

Tests that every single-point fault injected into the C11 header, Python
reference oracle, golden parity receipt, or Lean escape scanner is deterministically
killed (0 escaped mutants, 0 bare assert statements).
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, List, Tuple

STUDY_DIR = pathlib.Path(__file__).resolve().parent.parent
SRC_DIR = STUDY_DIR / "src"
PY_DIR = STUDY_DIR / "python"
LEAN_DIR = STUDY_DIR / "lean"
GOLDEN_PATH = STUDY_DIR / "receipts" / "parity_golden.json"

LEAN_FORBIDDEN_RE = re.compile(
    r"\b(axiom|sorry|admit|unsafe|native_decide)\b|@\[implemented_by",
)


def _strip_lean_comments(text: str) -> str:
    # Strip block comments /- ... -/ (non-nested and nested) and -- line comments
    out: List[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth > 0:
            if i + 1 < n and text[i] == "/" and text[i + 1] == "-":
                depth += 1
                i += 2
            elif i + 1 < n and text[i] == "-" and text[i + 1] == "/":
                depth -= 1
                i += 2
            else:
                if text[i] == "\n":
                    out.append("\n")
                i += 1
        else:
            if i + 1 < n and text[i] == "/" and text[i + 1] == "-":
                depth = 1
                i += 2
            elif i + 1 < n and text[i] == "-" and text[i + 1] == "-":
                while i < n and text[i] != "\n":
                    i += 1
            else:
                out.append(text[i])
                i += 1
    return "".join(out)


def _replace_once(text: str, old: str, new: str, name: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Mutant {name}: expected exactly 1 match for target, found {count}")
    return text.replace(old, new, 1)


def _run_c11_mutant(
    tmp: pathlib.Path,
    name: str,
    old: str,
    new: str,
    expect_compile_fail: bool = False,
) -> Tuple[bool, str]:
    mdir = tmp / name
    mdir.mkdir(parents=True, exist_ok=True)
    hdr = (SRC_DIR / "honex_24b.h").read_text(encoding="utf-8")
    mutated = _replace_once(hdr, old, new, name)
    (mdir / "honex_24b.h").write_text(mutated, encoding="utf-8")
    shutil.copy2(SRC_DIR / "honex_24b_cli.c", mdir / "honex_24b_cli.c")

    exe = mdir / "cli"
    comp = subprocess.run(
        [
            "gcc",
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            "-o",
            str(exe),
            str(mdir / "honex_24b_cli.c"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if comp.returncode != 0:
        return True, "killed_at_compile"
    if expect_compile_fail:
        return False, "ESCAPED: expected compile-time Static_assert failure"

    out_json = mdir / "out.json"
    run = subprocess.run(
        [str(exe), "--parity", str(out_json)],
        check=False,
        capture_output=True,
        text=True,
    )
    if run.returncode != 0:
        return True, "killed_at_runtime_exit"

    golden_bytes = GOLDEN_PATH.read_bytes()
    actual_bytes = out_json.read_bytes()
    if actual_bytes != golden_bytes:
        return True, "killed_by_parity_diff"
    return False, "ESCAPED: produced byte-identical parity receipt"


def _run_py_mutant(
    tmp: pathlib.Path,
    name: str,
    old: str,
    new: str,
) -> Tuple[bool, str]:
    mdir = tmp / name
    mdir.mkdir(parents=True, exist_ok=True)
    src = (PY_DIR / "honex_24b_oracle.py").read_text(encoding="utf-8")
    mutated = _replace_once(src, old, new, name)
    mscript = mdir / "honex_24b_oracle.py"
    mscript.write_text(mutated, encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(mscript), "--compare", str(GOLDEN_PATH)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return True, "killed_by_oracle_compare"
    return False, "ESCAPED: oracle compare returned 0"


def _run_receipt_mutant(
    tmp: pathlib.Path,
    name: str,
    old: str,
    new: str,
) -> Tuple[bool, str]:
    mdir = tmp / name
    mdir.mkdir(parents=True, exist_ok=True)
    txt = GOLDEN_PATH.read_text(encoding="utf-8")
    mutated = _replace_once(txt, old, new, name)
    mjson = mdir / "mut_golden.json"
    mjson.write_text(mutated, encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(PY_DIR / "honex_24b_oracle.py"),
            "--compare",
            str(mjson),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return True, "killed_by_receipt_tamper_check"
    return False, "ESCAPED: tampered receipt accepted"


def _run_lean_escape_mutant(
    tmp: pathlib.Path,
    name: str,
    inject_line: str,
) -> Tuple[bool, str]:
    lean_txt = _strip_lean_comments((LEAN_DIR / "HoneX24CausalCert.lean").read_text(encoding="utf-8"))
    if LEAN_FORBIDDEN_RE.search(lean_txt) is not None:
        return False, "BASELINE_ERROR: clean Lean source matched forbidden escape regex"
    mutated = lean_txt + "\n" + inject_line + "\n"
    if LEAN_FORBIDDEN_RE.search(mutated) is not None:
        return True, "killed_by_lean_escape_scanner"
    return False, "ESCAPED: Lean forbidden token not detected"


def main() -> int:
    if not GOLDEN_PATH.is_file():
        sys.stderr.write(f"ERROR: golden parity receipt missing at {GOLDEN_PATH}\n")
        return 1

    c11_mutants: List[Tuple[str, str, str, bool]] = [
        (
            "c11_state_size_32B",
            "    int64_t drift_q32; /* Slot 2 (8 B): regime-shift EWMA in [-SCALE32, +SCALE32] */\n} HoneX24State;",
            "    int64_t drift_q32;\n    int64_t extra_pad;\n} HoneX24State;",
            True,
        ),
        (
            "c11_fshr64_drop_minus_one",
            "    return -(int64_t)q - INT64_C(1);",
            "    return -(int64_t)q;",
            False,
        ),
        (
            "c11_fshr64_zero_shift_bug",
            "    if (k == 0U) {\n        return x;\n    }",
            "    if (k == 0U) {\n        return 0;\n    }",
            False,
        ),
        (
            "c11_disable_hard_debt_cap",
            "    const int esc = (st->debt_q32 >= cfg->d_hard_q32) ? 0 : ((m <= tau_eff) ? 1 : 0);",
            "    const int esc = (m <= tau_eff) ? 1 : 0;",
            False,
        ),
        (
            "c11_couple_q_ind_to_esc",
            "    const int q_ind = (m <= st->tau_q32) ? 1 : 0;",
            "    const int q_ind = esc;",
            False,
        ),
        (
            "c11_symmetric_kp_pos_to_9",
            "    cfg.kp_pos_shift = 4U;",
            "    cfg.kp_pos_shift = 9U;",
            False,
        ),
        (
            "c11_symmetric_kp_neg_to_4",
            "    cfg.kp_neg_shift = 9U;",
            "    cfg.kp_neg_shift = 4U;",
            False,
        ),
        (
            "c11_wrong_beta_shift",
            "    cfg.beta_shift = 9U;",
            "    cfg.beta_shift = 5U;",
            False,
        ),
        (
            "c11_disable_adaptive_gear",
            "    if (st->drift_q32 >= hi_fast) {\n        eta_shift = cfg->eta_fast_down;",
            "    if (0 && st->drift_q32 >= hi_fast) {\n        eta_shift = cfg->eta_fast_down;",
            False,
        ),
        (
            "c11_flip_delta_tau_sign",
            "    st->tau_q32 = honex24_clamp64(st->tau_q32 - delta_tau, 0, HONEX24_M_MAX_Q32);",
            "    st->tau_q32 = honex24_clamp64(st->tau_q32 + delta_tau, 0, HONEX24_M_MAX_Q32);",
            False,
        ),
        (
            "c11_drop_input_margin_clamp",
            "    const int64_t m = honex24_clamp64(margin_q32, 0, HONEX24_M_MAX_Q32);",
            "    const int64_t m = margin_q32;",
            False,
        ),
        (
            "c11_wrong_tau_floor",
            "#define HONEX24_TAU_FLOOR_Q32 (INT64_C(1) << 30)",
            "#define HONEX24_TAU_FLOOR_Q32 (INT64_C(1) << 28)",
            False,
        ),
    ]

    py_mutants: List[Tuple[str, str, str]] = [
        (
            "py_trunc_div_instead_of_floor",
            "    q = x // (1 << k)",
            "    q = int(x / (1 << k)) if k < 50 else x // (1 << k)",
        ),
        (
            "py_disable_hard_cap",
            "    if st.debt_q32 >= cfg.d_hard_q32:\n        esc = 0",
            "    if False and st.debt_q32 >= cfg.d_hard_q32:\n        esc = 0",
        ),
        (
            "py_wrong_debt_update_sign",
            "    debt_delta = _check_i64(esc_q32 - p_star_q32, \"debt_delta\")",
            "    debt_delta = _check_i64(p_star_q32 - esc_q32, \"debt_delta\")",
        ),
        (
            "py_wrong_d_hard_default",
            "    d_hard_q32: int = 16 * SCALE32",
            "    d_hard_q32: int = 8 * SCALE32",
        ),
        (
            "py_drop_eta_floor",
            "    if eta_q16 < 1:\n        eta_q16 = 1",
            "    if False and eta_q16 < 1:\n        eta_q16 = 1",
        ),
        (
            "py_wrong_p10_constant",
            "P10_Q16 = 6553",
            "P10_Q16 = 6554",
        ),
    ]

    receipt_mutants: List[Tuple[str, str, str]] = [
        (
            "receipt_flip_one_esc_count",
            "      \"esc_count\": 216,",
            "      \"esc_count\": 217,",
        ),
        (
            "receipt_flip_one_hex_char",
            "  \"fshr64_grid_fnv64\": \"eeaccccef9d6e36d\",",
            "  \"fshr64_grid_fnv64\": \"eeaccccef9d6e36e\",",
        ),
    ]

    lean_mutants: List[Tuple[str, str]] = [
        ("lean_inject_sorry", "theorem bad_sorry : True := by sorry"),
        ("lean_inject_axiom", "axiom bad_axiom : False"),
    ]

    results: List[Tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory(prefix="honex24_mut_") as td:
        tmp = pathlib.Path(td)
        for name, old, new, comp_fail in c11_mutants:
            killed, reason = _run_c11_mutant(tmp, name, old, new, comp_fail)
            results.append((name, killed, reason))
        for name, old, new in py_mutants:
            killed, reason = _run_py_mutant(tmp, name, old, new)
            results.append((name, killed, reason))
        for name, old, new in receipt_mutants:
            killed, reason = _run_receipt_mutant(tmp, name, old, new)
            results.append((name, killed, reason))
        for name, line in lean_mutants:
            killed, reason = _run_lean_escape_mutant(tmp, name, line)
            results.append((name, killed, reason))

    total = len(results)
    killed_n = sum(1 for _, k, _ in results if k)
    for name, killed, reason in results:
        tag = "KILLED" if killed else "ESCAPED"
        print(f"[{tag}] {name}: {reason}")
    print(f"MUTATION SUMMARY: {killed_n}/{total} killed ({total - killed_n} escaped)")
    if killed_n != total:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
