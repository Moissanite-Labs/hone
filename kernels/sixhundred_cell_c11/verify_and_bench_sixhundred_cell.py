"""Standalone C11 AVX-512 VBMI+VNNI Verification, 5-Seed Quality & 0-ULP Oracle,
23-Mutant R5 Suite (15 Scalar/Common + 8 AVX-512 SIMD-Only), and Synthetic Scale-2
Multi-Projection Sweep (with Matched 32,400-Row Vocabulary Baselines) for
Hone-0 v2 600-Cell+8 (1 B / 4D = 2.0000 bpw, 1 KiB L1 LUT).

Deterministic byte-identical JSON output in default / --scalar-only / --require-simd
verification modes across:
  python3 -I -B verify_and_bench_sixhundred_cell.py
  python3 -I -O -B verify_and_bench_sixhundred_cell.py
  python3 -I -B -W error verify_and_bench_sixhundred_cell.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import itertools
import json
import math
import os
import platform
import resource
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent

SHC_FMT_600CELL_2BPW = 1
SHC_FMT_TERNARY_5TRIT = 2
SHC_FMT_Q2_K = 3

CHI4_GAINS = (1.356056, 2.430043)
Q_SCALE = 52.0


def current_vmhwm_kib() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"VERIFICATION_FAILED: {msg}")


def arch_compile_flags(scalar_only: bool) -> List[str]:
    if scalar_only:
        mach = platform.machine().lower()
        if mach in ("x86_64", "amd64", "i386", "i686"):
            return ["-mno-avx512f", "-mno-avx512bw", "-mno-avx512vl", "-mno-avx512vbmi", "-mno-avx512vnni"]
        return []
    return ["-march=native"]


class ShcBlockQ2K(ctypes.Structure):
    _fields_ = [
        ("scales", ctypes.c_uint8 * 16),
        ("qs", ctypes.c_uint8 * 64),
        ("d", ctypes.c_uint16),
        ("dmin", ctypes.c_uint16),
    ]


class ShcBlockQ8K(ctypes.Structure):
    _fields_ = [
        ("d", ctypes.c_float),
        ("qs", ctypes.c_int8 * 256),
        ("bsums", ctypes.c_int16 * 16),
    ]


class ShcLayerDesc(ctypes.Structure):
    _fields_ = [
        ("rows", ctypes.c_int),
        ("cols", ctypes.c_int),
        ("fmt", ctypes.c_int),
        ("packed_row_bytes", ctypes.c_size_t),
        ("packed", ctypes.c_void_p),
        ("row_scales", ctypes.c_void_p),
    ]


require(ctypes.sizeof(ShcBlockQ2K) == 84, "ShcBlockQ2K size != 84")
require(ctypes.sizeof(ShcBlockQ8K) == 292, "ShcBlockQ8K size != 292")


# ============================================================================ #
# Independent Pure-Python 1 KiB 600-Cell+8 LUT & 0-ULP Reference Oracles       #
# ============================================================================ #

def build_python_600cell_1kib_lut() -> Tuple[np.ndarray, np.ndarray]:
    """Construct canonical 128-direction 600-cell+8 unit vectors and 256x4 int8 1 KiB LUT."""
    pts: List[List[float]] = []
    for i in range(4):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0, 0.0]
            v[i] = s
            pts.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=4):
        pts.append(list(signs))

    s5 = math.sqrt(5.0)
    phi = 0.5 * (1.0 + s5)
    inv_phi = 0.5 * (s5 - 1.0)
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
                    for idx, tgt in enumerate(p):
                        v[tgt] = base[idx]
                    pts.append(v)

    a, b = 7.0 + 3.0 * s5, 1.0 + s5
    hn = math.sqrt(a * a + 3.0 * b * b)
    for hs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        vh = [a / hn, hs[0] * b / hn, hs[1] * b / hn, hs[2] * b / hn]
        pts.append(vh)
        pts.append([-c for c in vh])

    dirs = np.array(pts, dtype=np.float64)
    require(dirs.shape == (128, 4), "600-cell+8 direction count != 128")
    require(bool(np.allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-12)), "600-cell+8 directions not unit norm")

    lut_i8 = np.empty((256, 4), dtype=np.int8)
    for gb in (0, 1):
        g = CHI4_GAINS[gb]
        for d in range(128):
            code = (gb << 7) | d
            q = np.rint(Q_SCALE * g * dirs[d]).astype(np.int64)
            require(bool(np.all((q >= -127) & (q <= 127))), "600-cell+8 int8 overflow")
            lut_i8[code] = q.astype(np.int8)
    require(lut_i8.nbytes == 1024, "600-cell+8 LUT must be 1,024 B (1.000 KiB)")
    return dirs, lut_i8


def py_quantize_act_i8(x: np.ndarray) -> Tuple[np.ndarray, np.float32]:
    xf = x.astype(np.float32)
    amax = float(np.max(np.abs(xf)))
    if amax <= 0.0:
        return np.zeros(len(xf), dtype=np.int8), np.float32(0.0)
    step = float(np.float32(amax)) / 127.0
    x_sc = np.float32(np.float32(amax) / np.float32(127.0))
    xq = np.clip(np.rint(xf.astype(np.float64) / step), -127, 127).astype(np.int8)
    return xq, x_sc


def py_gemv_600cell_oracle(
    packed: np.ndarray,
    row_scales: np.ndarray,
    lut_i8: np.ndarray,
    xq: np.ndarray,
    x_sc: np.float32,
) -> np.ndarray:
    rows, n_grp = packed.shape
    w_i8 = lut_i8[packed].reshape(rows, n_grp * 4).astype(np.int64)
    dots = (w_i8 @ xq.astype(np.int64)).astype(np.float32)
    comb_sc = np.float32(row_scales.astype(np.float32) * np.float32(x_sc))
    return np.float32(comb_sc * dots)


def max_ulp_f32(a: np.ndarray, b: np.ndarray) -> int:
    require(a.shape == b.shape and a.dtype == np.float32 and b.dtype == np.float32, "float32 shape mismatch")
    require(bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b))), "non-finite float32 output")
    ua = a.view(np.uint32).astype(np.int64)
    ub = b.view(np.uint32).astype(np.int64)
    diff = np.where((a == 0.0) & (b == 0.0), 0, np.abs(ua - ub))
    return int(np.max(diff))


# ============================================================================ #
# C11 Build, ASan+UBSan & TSan Standalone Harnesses, and Ctypes Binding        #
# ============================================================================ #

def bind_shc_lib(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i8_p = ctypes.POINTER(ctypes.c_int8)
    f32_p = ctypes.POINTER(ctypes.c_float)
    q2_p = ctypes.POINTER(ShcBlockQ2K)
    q8_p = ctypes.POINTER(ShcBlockQ8K)

    lib.shc_init.argtypes = []
    lib.shc_init.restype = ctypes.c_int
    lib.shc_has_avx512_vbmi_vnni.argtypes = []
    lib.shc_has_avx512_vbmi_vnni.restype = ctypes.c_int
    lib.shc_get_lut_i8.argtypes = []
    lib.shc_get_lut_i8.restype = i8_p
    lib.shc_get_codebook_f32.argtypes = []
    lib.shc_get_codebook_f32.restype = f32_p

    lib.shc_quantize_act_i8.argtypes = [f32_p, ctypes.c_int, i8_p, f32_p]
    lib.shc_quantize_act_i8.restype = ctypes.c_int
    lib.shc_quantize_act_q8k.argtypes = [f32_p, ctypes.c_int, q8_p]
    lib.shc_quantize_act_q8k.restype = ctypes.c_int

    lib.shc_encode_600cell.argtypes = [f32_p, ctypes.c_int, ctypes.c_int, u8_p, f32_p]
    lib.shc_encode_600cell.restype = ctypes.c_int
    lib.shc_dequantize_600cell.argtypes = [u8_p, f32_p, ctypes.c_int, ctypes.c_int, f32_p]
    lib.shc_dequantize_600cell.restype = ctypes.c_int

    lib.shc_encode_ternary_5trit.argtypes = [f32_p, ctypes.c_int, ctypes.c_int, u8_p, f32_p]
    lib.shc_encode_ternary_5trit.restype = ctypes.c_int
    lib.shc_dequantize_ternary_5trit.argtypes = [u8_p, f32_p, ctypes.c_int, ctypes.c_int, f32_p]
    lib.shc_dequantize_ternary_5trit.restype = ctypes.c_int

    lib.shc_encode_q2k.argtypes = [f32_p, ctypes.c_int, ctypes.c_int, q2_p]
    lib.shc_encode_q2k.restype = ctypes.c_int
    lib.shc_dequantize_q2k.argtypes = [q2_p, ctypes.c_int, ctypes.c_int, f32_p]
    lib.shc_dequantize_q2k.restype = ctypes.c_int

    lib.shc_gemv_600cell_i8.argtypes = [
        u8_p, f32_p, i8_p, ctypes.c_float, f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.shc_gemv_600cell_i8.restype = ctypes.c_int

    lib.shc_gemv_ternary_5trit_f32.argtypes = [
        u8_p, f32_p, f32_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.shc_gemv_ternary_5trit_f32.restype = ctypes.c_int

    lib.shc_gemv_q2k_q8k.argtypes = [
        q2_p, q8_p, f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.shc_gemv_q2k_q8k.restype = ctypes.c_int

    lib.shc_bench_layer_suite_us.argtypes = [
        ctypes.POINTER(ShcLayerDesc), ctypes.c_int, f32_p, f32_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ]
    lib.shc_bench_layer_suite_us.restype = ctypes.c_double

    require(bool(lib.shc_get_lut_i8()), "shc_get_lut_i8 lazy init returned NULL")
    require(bool(lib.shc_get_codebook_f32()), "shc_get_codebook_f32 lazy init returned NULL")
    require(lib.shc_init() == 0, "shc_init failed")
    return lib


def build_shc_lib(
    out_so: Path,
    c_source: Optional[Path] = None,
    opt_flag: str = "-O3",
    scalar_only: bool = False,
) -> ctypes.CDLL:
    src = c_source if c_source is not None else (HERE / "sixhundred_cell_c11.c")
    cmd = [
        "gcc", "-std=c11", opt_flag, *arch_compile_flags(scalar_only),
        "-ffp-contract=off", "-Wall", "-Wextra", "-Werror", "-pthread",
        "-shared", "-fPIC", "-I", str(HERE), str(src), "-o", str(out_so), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 and not scalar_only:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        res = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
    require(res.returncode == 0, f"sixhundred_cell_c11 compile failed: {res.stderr}")
    return bind_shc_lib(out_so)


def _sanitizer_harness_source(cols: int) -> str:
    return (
        '#define _POSIX_C_SOURCE 200809L\n'
        '#include "sixhundred_cell_c11.h"\n'
        '#include <pthread.h>\n'
        '#include <stdlib.h>\n'
        '#include <string.h>\n'
        'typedef struct {\n'
        '    pthread_barrier_t *bar;\n'
        '    int tid;\n'
        '    int ok;\n'
        '    int8_t lut_copy[1024];\n'
        '    float cb_copy[1024];\n'
        '} init_arg_t;\n'
        'static void *concurrent_init_worker(void *p) {\n'
        '    init_arg_t *a = (init_arg_t *)p;\n'
        '    pthread_barrier_wait(a->bar);\n'
        '    const int8_t *lut = NULL;\n'
        '    const float *cb = NULL;\n'
        '    if ((a->tid % 3) == 0) {\n'
        '        lut = shc_get_lut_i8();\n'
        '        cb = shc_get_codebook_f32();\n'
        '    } else if ((a->tid % 3) == 1) {\n'
        '        cb = shc_get_codebook_f32();\n'
        '        lut = shc_get_lut_i8();\n'
        '    } else {\n'
        '        if (shc_init() != 0) { a->ok = 0; return NULL; }\n'
        '        lut = shc_get_lut_i8();\n'
        '        cb = shc_get_codebook_f32();\n'
        '    }\n'
        '    if (lut == NULL || cb == NULL) { a->ok = 0; return NULL; }\n'
        '    memcpy(a->lut_copy, lut, 1024);\n'
        '    memcpy(a->cb_copy, cb, 1024 * sizeof(float));\n'
        '    a->ok = 1;\n'
        '    return NULL;\n'
        '}\n'
        'int main(void) {\n'
        '    /* 1. Race 8 first-callers across shc_get_lut_i8, shc_get_codebook_f32, and shc_init */\n'
        '    pthread_barrier_t bar;\n'
        '    if (pthread_barrier_init(&bar, NULL, 8) != 0) return 10;\n'
        '    pthread_t th[8];\n'
        '    init_arg_t args[8];\n'
        '    for (int i = 0; i < 8; ++i) {\n'
        '        args[i].bar = &bar;\n'
        '        args[i].tid = i;\n'
        '        args[i].ok = 0;\n'
        '        if (pthread_create(&th[i], NULL, concurrent_init_worker, &args[i]) != 0) return 11;\n'
        '    }\n'
        '    for (int i = 0; i < 8; ++i) pthread_join(th[i], NULL);\n'
        '    pthread_barrier_destroy(&bar);\n'
        '    for (int i = 0; i < 8; ++i) {\n'
        '        if (!args[i].ok) return 12;\n'
        '        if (memcmp(args[0].lut_copy, args[i].lut_copy, 1024) != 0) return 13;\n'
        '        if (memcmp(args[0].cb_copy, args[i].cb_copy, 1024 * sizeof(float)) != 0) return 14;\n'
        '    }\n'
        '    /* 2. Odd-tail encode/dequant/GEMV checks across 1T and 4T */\n'
        f'    const int R = 67, C = {cols};\n'
        '    float *W = (float *)malloc((size_t)(R * C) * sizeof(float));\n'
        '    float *x = (float *)malloc((size_t)C * sizeof(float));\n'
        '    float *y = (float *)malloc((size_t)R * sizeof(float));\n'
        '    float *deq = (float *)malloc((size_t)(R * C) * sizeof(float));\n'
        '    for (int i = 0; i < R * C; ++i) W[i] = 0.02f * (float)((i % 29) - 14);\n'
        '    for (int i = 0; i < C; ++i) x[i] = 0.05f * (float)((i % 17) - 8);\n'
        '    uint8_t *p600 = (uint8_t *)malloc((size_t)(R * (C / 4)));\n'
        '    float *s600 = (float *)malloc((size_t)R * sizeof(float));\n'
        '    int8_t *xq = (int8_t *)malloc((size_t)C);\n'
        '    float xsc = 0.0f;\n'
        '    if (shc_encode_600cell(W, R, C, p600, s600) != 0) return 2;\n'
        '    if (shc_dequantize_600cell(p600, s600, R, C, deq) != 0) return 3;\n'
        '    if (shc_quantize_act_i8(x, C, xq, &xsc) != 0) return 4;\n'
        '    if (shc_gemv_600cell_i8(p600, s600, xq, xsc, y, R, C, 1, 0) != 0) return 5;\n'
        '    if (shc_gemv_600cell_i8(p600, s600, xq, xsc, y, R, C, 4, 1) != 0) return 6;\n'
        '    int G = (C + 4) / 5;\n'
        '    uint8_t *pt = (uint8_t *)malloc((size_t)(R * G));\n'
        '    float *st = (float *)malloc((size_t)R * sizeof(float));\n'
        '    if (shc_encode_ternary_5trit(W, R, C, pt, st) != 0) return 7;\n'
        '    if (shc_dequantize_ternary_5trit(pt, st, R, C, deq) != 0) return 8;\n'
        '    if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 1) != 0) return 9;\n'
        '    if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 4) != 0) return 15;\n'
        '    /* 3. Malformed packed ternary bytes (>= 243) regression tests across every row path */\n'
        '    const uint8_t bad_vals[3] = {243u, 244u, 255u};\n'
        '    const int bad_rows[3] = {0, 3, R - 1};\n'
        '    const int bad_cols[3] = {0, (G > 1 ? G - 2 : 0), G - 1};\n'
        '    for (int k = 0; k < 3; ++k) {\n'
        '        size_t pos = (size_t)bad_rows[k] * (size_t)G + (size_t)bad_cols[k];\n'
        '        uint8_t saved = pt[pos];\n'
        '        pt[pos] = bad_vals[k];\n'
        '        if (shc_dequantize_ternary_5trit(pt, st, R, C, deq) >= 0) return 20 + k;\n'
        '        if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 1) >= 0) return 30 + k;\n'
        '        if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 4) >= 0) return 40 + k;\n'
        '        shc_layer_desc ld = {R, C, SHC_FMT_TERNARY_5TRIT, (size_t)G, pt, st};\n'
        '        if (shc_bench_layer_suite_us(&ld, 1, x, y, 4, 1, 1, 1) >= 0.0) return 50 + k;\n'
        '        pt[pos] = saved;\n'
        '    }\n'
        '    /* Max valid ternary byte 242 must succeed */\n'
        '    pt[(size_t)(R - 1) * (size_t)G + (size_t)(G - 1)] = 242u;\n'
        '    if (shc_dequantize_ternary_5trit(pt, st, R, C, deq) != 0) return 55;\n'
        '    if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 4) != 0) return 56;\n'
        '    int nb = (C + 255) / 256;\n'
        '    shc_block_q2_K *bq2 = (shc_block_q2_K *)malloc((size_t)(R * nb) * sizeof(shc_block_q2_K));\n'
        '    shc_block_q8_K *bq8 = (shc_block_q8_K *)malloc((size_t)nb * sizeof(shc_block_q8_K));\n'
        '    if (shc_encode_q2k(W, R, C, bq2) != 0) return 60;\n'
        '    if (shc_quantize_act_q8k(x, C, bq8) != 0) return 61;\n'
        '    if (shc_gemv_q2k_q8k(bq2, bq8, y, R, C, 1, 0) != 0) return 62;\n'
        '    if (shc_gemv_q2k_q8k(bq2, bq8, y, R, C, 4, 1) != 0) return 63;\n'
        '    free(bq2); free(bq8); free(pt); free(st); free(p600); free(s600); free(xq);\n'
        '    free(deq); free(y); free(x); free(W);\n'
        '    return 0;\n'
        '}\n'
    )


def run_asan_ubsan_check(tmpdir: Path, scalar_only: bool = False) -> bool:
    c_src = HERE / "sixhundred_cell_c11.c"
    harness = tmpdir / "asan_shc.c"
    exe = tmpdir / "asan_shc"
    harness.write_text(_sanitizer_harness_source(2496), encoding="utf-8")
    cmd = [
        "gcc", "-std=c11", "-O2", *arch_compile_flags(scalar_only), "-ffp-contract=off",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(HERE),
        str(harness), str(c_src), "-o", str(exe), "-lm",
    ]
    rc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if rc.returncode != 0 and not scalar_only:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        rc = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
    require(rc.returncode == 0, f"ASan+UBSan compile failed: {rc.stderr}")
    rx = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    require(rx.returncode == 0, f"ASan+UBSan run failed (rc={rx.returncode}): {rx.stderr}")
    return True


def run_tsan_check(tmpdir: Path, scalar_only: bool = False) -> bool:
    c_src = HERE / "sixhundred_cell_c11.c"
    harness = tmpdir / "tsan_shc.c"
    exe = tmpdir / "tsan_shc"
    harness.write_text(_sanitizer_harness_source(512), encoding="utf-8")
    cmd = [
        "gcc", "-std=c11", "-O2", *arch_compile_flags(scalar_only), "-ffp-contract=off",
        "-fsanitize=thread", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(HERE),
        str(harness), str(c_src), "-o", str(exe), "-lm",
    ]
    rc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if rc.returncode != 0 and not scalar_only:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        rc = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
    require(rc.returncode == 0, f"TSan compile failed: {rc.stderr}")
    rx = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    require(rx.returncode == 0, f"TSan run failed (rc={rx.returncode}): {rx.stderr}")
    return True


# ============================================================================ #
# 23-Mutant R5 Verification Suite (15 Scalar/Common + 8 AVX-512 SIMD-Only)     #
# ============================================================================ #

# Tuple layout: (name, edits, kind, requires_simd)
SHC_MUTATIONS: List[Tuple[str, List[Tuple[str, str]], str, bool]] = [
    # --- 8 AVX-512 VBMI+VNNI SIMD-only mutants (executed only when AVX-512 is compiled in) ---
    (
        "M01_vbmi_hi_gain_blend_swap",
        [
            ("__m512i w_u8 = _mm512_mask_blend_epi8((hi_m), w_lo, w_hi);",
             "__m512i w_u8 = _mm512_mask_blend_epi8((hi_m), w_hi, w_lo);"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M02_vbmi_plane1_lut_corrupt",
        [
            ("g_lut_u8_p[k][code]    = (uint8_t)(qi + 128L);",
             "g_lut_u8_p[k][code]    = (uint8_t)((k == 1 ? 0L : qi) + 128L);"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M03_vbmi_plane2_lut_corrupt",
        [
            ("out->x_plane[2][g] = v2;", "out->x_plane[2][g] = v0;"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M04_vbmi_plane3_lut_corrupt",
        [
            ("out->x_plane[3][g] = v3;", "out->x_plane[3][g] = (int8_t)(-v3);"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M05_vnni_bias_128_corrupt",
        [
            ("const int32_t bias_corr   = 128 * xp->x_sum;",
             "const int32_t bias_corr   = 64 * xp->x_sum;"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M06_tail_mask_truncation",
        [
            ("const __mmask64 tail_mask = (tail_rem > 0) ? ((1ULL << tail_rem) - 1ULL) : 0ULL;",
             "const __mmask64 tail_mask = 0ULL;"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M13_4row_unroll_row3_scale_bug",
        [
            ("y[r + 3] = (row_scales[r + 3] * x_sc) * (float)(_mm512_reduce_add_epi32(acc3) - bias_corr);",
             "y[r + 3] = (row_scales[r + 0] * x_sc) * (float)(_mm512_reduce_add_epi32(acc3) - bias_corr);"),
        ],
        "600cell_simd",
        True,
    ),
    (
        "M18_q2k_4bit_scale_mask_corrupt",
        [
            ("_mm_set1_epi8(0x0F)", "_mm_set1_epi8(0x03)"),
        ],
        "q2k_simd",
        True,
    ),
    # --- 15 Scalar & ISA-independent mutants (always executed on scalar-only and AVX-512 targets) ---
    (
        "M07_chi4_gain0_corrupt",
        [
            ("static const double G_CHI4_GAINS[2] = {1.356056, 2.430043};",
             "static const double G_CHI4_GAINS[2] = {0.756056, 2.430043};"),
        ],
        "lut_sha",
        False,
    ),
    (
        "M08_chi4_gain1_corrupt",
        [
            ("static const double G_CHI4_GAINS[2] = {1.356056, 2.430043};",
             "static const double G_CHI4_GAINS[2] = {1.356056, 1.430043};"),
        ],
        "lut_sha",
        False,
    ),
    (
        "M09_600cell_golden_phi_corrupt",
        [
            ("const double phi     = 0.5 * (1.0 + s5);", "const double phi     = 0.5 * (1.0 + 2.0);"),
        ],
        "lut_sha",
        False,
    ),
    (
        "M10_120cell_deep_hole_corrupt",
        [
            ("const double a = 7.0 + 3.0 * s5;", "const double a = 3.0 + 3.0 * s5;"),
        ],
        "lut_sha",
        False,
    ),
    (
        "M11_q_scale_52_corrupt",
        [
            ("static const double G_Q_SCALE       = 52.0;", "static const double G_Q_SCALE       = 32.0;"),
        ],
        "lut_sha",
        False,
    ),
    (
        "M12_act_i8_scale_divisor_corrupt",
        [
            ("*out_scale = amax / 127.0f;", "*out_scale = amax / 63.0f;"),
        ],
        "act_i8",
        False,
    ),
    (
        "M14_encoder_gain_bit_invert",
        [
            ("int gb = (best_dot >= mid_gain) ? 1 : 0;", "int gb = (best_dot >= mid_gain) ? 0 : 1;"),
        ],
        "mse_600cell",
        False,
    ),
    (
        "M15_ternary_base3_radix_corrupt",
        [
            ("float c0[3] = {-v0, 0.0f, v0};", "float c0[3] = {v0, 0.0f, v0};"),
        ],
        "ternary",
        False,
    ),
    (
        "M16_ternary_row_scale_sign_flip",
        [
            ("for (int r = r_begin; r < r_end; ++r) y[r] = y[r] * row_scales[r];",
             "for (int r = r_begin; r < r_end; ++r) y[r] = y[r] * (-row_scales[r]);"),
        ],
        "ternary",
        False,
    ),
    (
        "M17_q2k_min_subtraction_flip",
        [
            ("row_sum = row_sum + (pos_t - min_t);", "row_sum = row_sum + (pos_t + min_t);"),
        ],
        "q2k_scalar",
        False,
    ),
    (
        "S01_scalar_600cell_gain_bit_flip",
        [
            ("int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g) {\n            const int8_t *qi = g_lut_i8[p_row[g]];",
             "int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g) {\n            const int8_t *qi = g_lut_i8[p_row[g] ^ 0x80u];"),
        ],
        "600cell_scalar",
        False,
    ),
    (
        "S02_scalar_600cell_plane1_drop",
        [
            ("+ (int32_t)qi[1] * (int32_t)x_q[4 * g + 1]", "+ 0 * (int32_t)x_q[4 * g + 1]"),
        ],
        "600cell_scalar",
        False,
    ),
    (
        "S03_scalar_600cell_tail_truncation",
        [
            ("int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g)",
             "int32_t dot = 0;\n        for (int g = 0; g < (n_grp / 64) * 64; ++g)"),
        ],
        "600cell_scalar",
        False,
    ),
    (
        "S04_scalar_q2k_4bit_scale_mask_corrupt",
        [
            ("int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x0Fu);",
             "int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x03u);"),
        ],
        "q2k_scalar",
        False,
    ),
    (
        "S05_ternary_malformed_code_validation_bypass",
        [
            ("if (packed[i] >= SHC_TERNARY_STATES) {\n            return -5;\n        }",
             "(void)packed[i];"),
        ],
        "ternary_malformed",
        False,
    ),
]


def verify_malformed_ternary_rejection(lib: ctypes.CDLL) -> None:
    """Verify packed ternary bytes >= 243 are rejected cleanly across all row paths and entry points."""
    rows, cols = 67, 2496  # non-multiple of 4 rows and non-multiple of 5 cols
    g_per_row = (cols + 4) // 5
    rng = np.random.Generator(np.random.PCG64(424242))
    pt = np.ascontiguousarray(rng.integers(0, 243, size=(rows, g_per_row), dtype=np.uint8))
    st = np.full(rows, 0.025, dtype=np.float32)
    x = np.ascontiguousarray(rng.standard_normal(cols) * 0.4, dtype=np.float32)
    y = np.empty(rows, dtype=np.float32)
    deq = np.empty((rows, cols), dtype=np.float32)

    # Max valid code 242 must succeed
    pt[rows - 1, g_per_row - 1] = 242
    require(
        lib.shc_dequantize_ternary_5trit(
            pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            rows, cols, deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) == 0,
        "valid max ternary code 242 rejected by shc_dequantize_ternary_5trit",
    )
    for nth in (1, 4):
        require(
            lib.shc_gemv_ternary_5trit_f32(
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rows, cols, nth,
            ) == 0,
            f"valid max ternary code 242 rejected by shc_gemv_ternary_5trit_f32 ({nth}T)",
        )

    # Invalid codes (243, 244, 255) across 4-row unrolled path, tg tail, and scalar row tail (rows - 1)
    test_cases = [
        (0, 0, 243),
        (3, g_per_row - 2, 244),
        (rows - 1, g_per_row - 1, 255),
    ]
    for r_idx, g_idx, bad_code in test_cases:
        saved = int(pt[r_idx, g_idx])
        pt[r_idx, g_idx] = bad_code
        require(
            lib.shc_dequantize_ternary_5trit(
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rows, cols, deq.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) < 0,
            f"malformed ternary byte {bad_code} at ({r_idx},{g_idx}) accepted by shc_dequantize_ternary_5trit",
        )
        for nth in (1, 4):
            require(
                lib.shc_gemv_ternary_5trit_f32(
                    pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rows, cols, nth,
                ) < 0,
                f"malformed ternary byte {bad_code} at ({r_idx},{g_idx}) accepted by shc_gemv_ternary_5trit_f32 ({nth}T)",
            )
        ld = (ShcLayerDesc * 1)(ShcLayerDesc(rows, cols, SHC_FMT_TERNARY_5TRIT, g_per_row, pt.ctypes.data, st.ctypes.data))
        rc_suite = float(
            lib.shc_bench_layer_suite_us(
                ld, 1,
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                4, 1, 1, 1,
            )
        )
        require(
            rc_suite < 0.0,
            f"malformed ternary byte {bad_code} at ({r_idx},{g_idx}) accepted by shc_bench_layer_suite_us",
        )
        pt[r_idx, g_idx] = saved


def verify_multi_seed_and_mutants(
    tmpdir: Path,
    lib: ctypes.CDLL,
    py_lut_i8: np.ndarray,
    scalar_only: bool = False,
    require_simd: bool = False,
) -> Dict[str, Any]:
    simd_available = bool(lib.shc_has_avx512_vbmi_vnni())
    if scalar_only:
        require(not simd_available, "scalar-only build unexpectedly compiled with AVX-512 VBMI+VNNI")
    if require_simd:
        require(
            simd_available,
            "AVX-512 VBMI+VNNI SIMD coverage required (--require-simd) but unavailable on this build/host",
        )

    c_lut = np.ctypeslib.as_array(lib.shc_get_lut_i8(), shape=(256, 4)).copy()
    require(bool(np.array_equal(py_lut_i8, c_lut)), "1 KiB 600-cell+8 LUT mismatch between Python and C11")
    c_cb = np.ctypeslib.as_array(lib.shc_get_codebook_f32(), shape=(256, 4)).copy()
    require(bool(np.all(np.isfinite(c_cb))), "C11 float32 codebook contains non-finite values")
    lut_sha = hashlib.sha256(py_lut_i8.tobytes()).hexdigest()

    verify_malformed_ternary_rejection(lib)

    seeds = (42, 137, 2026, 202612, 99991)
    shapes = ((128, 1024), (128, 2496), (128, 896))
    cb_lloyd_q2 = np.array([-1.5104, -0.4528, 0.4528, 1.5104], dtype=np.float64)

    seed_records = []
    for seed in seeds:
        rng = np.random.Generator(np.random.PCG64(seed))
        mse_600_list, mse_tern_list, mse_q2_scalar_list, mse_q2k_list = [], [], [], []
        for rows, cols in shapes:
            w_f64 = rng.standard_normal((rows, cols))
            w_f64 /= np.linalg.norm(w_f64, axis=1, keepdims=True)
            w_f32 = np.ascontiguousarray(w_f64, dtype=np.float32)
            x_f32 = np.ascontiguousarray(rng.standard_normal(cols) * 0.5, dtype=np.float32)

            p600 = np.empty((rows, cols // 4), dtype=np.uint8)
            s600 = np.empty(rows, dtype=np.float32)
            require(
                lib.shc_encode_600cell(
                    w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rows, cols,
                    p600.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    s600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ) == 0,
                "shc_encode_600cell failed",
            )

            # 1. 0-ULP parity across Python oracle, C11 scalar, and C11 AVX-512 (or scalar fallback) across 1T/4T/8T
            xq_py, xsc_py = py_quantize_act_i8(x_f32)
            xq_c = np.empty(cols, dtype=np.int8)
            xsc_c = ctypes.c_float(0.0)
            require(
                lib.shc_quantize_act_i8(
                    x_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    cols,
                    xq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                    ctypes.byref(xsc_c),
                ) == 0,
                "shc_quantize_act_i8 failed",
            )
            require(bool(np.array_equal(xq_py, xq_c)) and np.float32(xsc_c.value) == xsc_py, "act_i8 mismatch")

            y_py = py_gemv_600cell_oracle(p600, s600, py_lut_i8, xq_py, xsc_py)
            for use_simd in (0, 1):
                for nth in (1, 4, 8):
                    y_c = np.empty(rows, dtype=np.float32)
                    require(
                        lib.shc_gemv_600cell_i8(
                            p600.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            s600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            xq_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                            xsc_c.value,
                            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                            rows, cols, nth, use_simd,
                        ) == 0,
                        "shc_gemv_600cell_i8 failed",
                    )
                    u = max_ulp_f32(y_c, y_py)
                    require(u == 0, f"600-cell+8 ULP={u} seed={seed} shape=({rows},{cols}) simd={use_simd} nth={nth}")

            # 2. Reconstruction MSE comparison on unit-norm rows
            deq_600 = np.empty((rows, cols), dtype=np.float32)
            require(
                lib.shc_dequantize_600cell(
                    p600.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    s600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rows, cols, deq_600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ) == 0,
                "shc_dequantize_600cell failed",
            )
            mse_600_list.append(float(np.mean(np.sum((w_f64 - deq_600.astype(np.float64)) ** 2, axis=1))))

            pt = np.empty((rows, (cols + 4) // 5), dtype=np.uint8)
            st = np.empty(rows, dtype=np.float32)
            require(
                lib.shc_encode_ternary_5trit(
                    w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rows, cols,
                    pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ) == 0,
                "shc_encode_ternary_5trit failed",
            )
            deq_t = np.empty((rows, cols), dtype=np.float32)
            require(
                lib.shc_dequantize_ternary_5trit(
                    pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    rows, cols, deq_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ) == 0,
                "shc_dequantize_ternary_5trit failed",
            )
            mse_tern_list.append(float(np.mean(np.sum((w_f64 - deq_t.astype(np.float64)) ** 2, axis=1))))

            # Equal-rate 2.00-bpw scalar Lloyd-Max Q2
            w_std = np.sqrt(np.mean(w_f64 ** 2, axis=1, keepdims=True))
            wn = w_f64 / w_std
            q2_s = cb_lloyd_q2[np.argmin(np.abs(wn[:, :, None] - cb_lloyd_q2[None, None, :]), axis=-1)]
            b2 = np.sum(w_f64 * q2_s, axis=1, keepdims=True) / np.sum(q2_s ** 2, axis=1, keepdims=True)
            mse_q2_scalar_list.append(float(np.mean(np.sum((w_f64 - b2 * q2_s) ** 2, axis=1))))

            nb = (cols + 255) // 256
            bq2 = (ShcBlockQ2K * (rows * nb))()
            require(
                lib.shc_encode_q2k(w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, bq2) == 0,
                "shc_encode_q2k failed",
            )
            deq_q2k = np.empty((rows, cols), dtype=np.float32)
            require(
                lib.shc_dequantize_q2k(bq2, rows, cols, deq_q2k.ctypes.data_as(ctypes.POINTER(ctypes.c_float))) == 0,
                "shc_dequantize_q2k failed",
            )
            mse_q2k_list.append(float(np.mean(np.sum((w_f64 - deq_q2k.astype(np.float64)) ** 2, axis=1))))

        m600 = float(np.mean(mse_600_list))
        mtern = float(np.mean(mse_tern_list))
        mq2s = float(np.mean(mse_q2_scalar_list))
        mq2k = float(np.mean(mse_q2k_list))
        require(m600 < mq2s < mtern, f"600-cell+8 failed to beat scalar Q2 and ternary on seed={seed}")
        seed_records.append({
            "seed": seed,
            "mse_600cell_2bpw": round(m600, 6),
            "mse_scalar_q2_2bpw": round(mq2s, 6),
            "mse_hone0_ternary_1p6bpw": round(mtern, 6),
            "mse_q2k_2p625bpw_padded": round(mq2k, 6),
            "vs_ternary_mse_delta_pct": round((m600 / mtern - 1.0) * 100.0, 2),
            "vs_scalar_q2_mse_delta_pct": round((m600 / mq2s - 1.0) * 100.0, 2),
        })

    # Run 23-mutant R5 suite (15 scalar/common always; 8 AVX-512 SIMD-only when SIMD is active)
    c_src_text = (HERE / "sixhundred_cell_c11.c").read_text(encoding="utf-8")
    mut_jobs: List[Tuple[str, str, bool, Path, Path]] = []
    unavailable_names: List[str] = []

    for idx, (m_name, edits, kind, req_simd) in enumerate(SHC_MUTATIONS):
        mut_text = c_src_text
        for old, new in edits:
            require(mut_text.count(old) == 1, f"Mutation {m_name} target count != 1: {old}")
            mut_text = mut_text.replace(old, new, 1)
        if req_simd and not simd_available:
            unavailable_names.append(m_name)
            continue
        mc = tmpdir / f"shc_mut_{idx:02d}.c"
        mso = tmpdir / f"shc_mut_{idx:02d}.so"
        mc.write_text(mut_text, encoding="utf-8")
        mut_jobs.append((m_name, kind, req_simd, mc, mso))

    def _compile_one(j_t: Tuple[str, str, bool, Path, Path]) -> Path:
        _, _, _, mc, mso = j_t
        build_shc_lib(mso, c_source=mc, opt_flag="-O1", scalar_only=scalar_only)
        return mso

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        list(ex.map(_compile_one, mut_jobs))

    # Deterministic probe tensors (`Rm = 35, Cm = 2496` exercises 4-row unroll + row tail + ZMM tail_rem=48)
    rng_m = np.random.Generator(np.random.PCG64(77777))
    Rm, Cm = 35, 2496
    Wm = np.ascontiguousarray(rng_m.standard_normal((Rm, Cm)) * 0.1, dtype=np.float32)
    xm = np.ascontiguousarray(rng_m.standard_normal(Cm) * 0.4, dtype=np.float32)

    p600_ref = np.empty((Rm, Cm // 4), dtype=np.uint8)
    s600_ref = np.empty(Rm, dtype=np.float32)
    lib.shc_encode_600cell(
        Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm,
        p600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    xq_ref, xsc_ref = py_quantize_act_i8(xm)
    y600_ref = py_gemv_600cell_oracle(p600_ref, s600_ref, py_lut_i8, xq_ref, xsc_ref)
    deq600_ref = np.empty((Rm, Cm), dtype=np.float32)
    lib.shc_dequantize_600cell(
        p600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        s600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Rm, Cm, deq600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    mse600_ref = float(np.mean((Wm - deq600_ref) ** 2))

    pt_ref = np.empty((Rm, (Cm + 4) // 5), dtype=np.uint8)
    st_ref = np.empty(Rm, dtype=np.float32)
    ytern_ref = np.empty(Rm, dtype=np.float32)
    lib.shc_encode_ternary_5trit(
        Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm,
        pt_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        st_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    lib.shc_gemv_ternary_5trit_f32(
        pt_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        st_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ytern_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Rm, Cm, 4,
    )
    ytern_1t = np.empty(Rm, dtype=np.float32)
    lib.shc_gemv_ternary_5trit_f32(
        pt_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        st_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ytern_1t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        Rm, Cm, 1,
    )
    require(max_ulp_f32(ytern_1t, ytern_ref) == 0, "ternary 1T vs 4T mismatch")

    pt_malformed = pt_ref.copy()
    pt_malformed[Rm - 1, pt_malformed.shape[1] - 1] = 255

    nb_m = (Cm + 255) // 256
    bq2_ref = (ShcBlockQ2K * (Rm * nb_m))()
    bq8_ref = (ShcBlockQ8K * nb_m)()
    yq2k_ref_scalar = np.empty(Rm, dtype=np.float32)
    yq2k_ref_simd = np.empty(Rm, dtype=np.float32)
    lib.shc_encode_q2k(Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, bq2_ref)
    lib.shc_quantize_act_q8k(xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Cm, bq8_ref)
    lib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, yq2k_ref_scalar.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 0)
    lib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, yq2k_ref_simd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 1)
    require(max_ulp_f32(yq2k_ref_scalar, yq2k_ref_simd) == 0, "Q2_K scalar vs SIMD mismatch")

    killed_scalar: List[str] = []
    killed_simd: List[str] = []
    for m_name, kind, req_simd, _, mso in mut_jobs:
        mlib = bind_shc_lib(mso)
        if kind == "lut_sha":
            mlut = np.ctypeslib.as_array(mlib.shc_get_lut_i8(), shape=(256, 4)).copy()
            require(not bool(np.array_equal(mlut, py_lut_i8)), f"SURVIVING_MUTANT: {m_name}")
        elif kind == "act_i8":
            xq_m = np.empty(Cm, dtype=np.int8)
            xsc_m = ctypes.c_float(0.0)
            mlib.shc_quantize_act_i8(
                xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Cm, xq_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), ctypes.byref(xsc_m),
            )
            require(np.float32(xsc_m.value) != xsc_ref or not bool(np.array_equal(xq_m, xq_ref)), f"SURVIVING_MUTANT: {m_name}")
        elif kind == "600cell_simd":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_600cell_i8(
                p600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xq_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                float(xsc_ref),
                ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Rm, Cm, 4, 1,
            )
            require(max_ulp_f32(ym, y600_ref) > 0, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "600cell_scalar":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_600cell_i8(
                p600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s600_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xq_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                float(xsc_ref),
                ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Rm, Cm, 4, 0,
            )
            require(max_ulp_f32(ym, y600_ref) > 0, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "mse_600cell":
            pm = np.empty((Rm, Cm // 4), dtype=np.uint8)
            sm = np.empty(Rm, dtype=np.float32)
            dm = np.empty((Rm, Cm), dtype=np.float32)
            mlib.shc_encode_600cell(
                Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm,
                pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            mlib.shc_dequantize_600cell(
                pm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                sm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Rm, Cm, dm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            mse_mut = float(np.mean((Wm - dm) ** 2))
            require(mse_mut > 1.10 * mse600_ref, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "ternary":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_ternary_5trit_f32(
                pt_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Rm, Cm, 4,
            )
            require(max_ulp_f32(ym, ytern_ref) > 0, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "ternary_malformed":
            ym = np.empty(Rm, dtype=np.float32)
            rc_m = mlib.shc_gemv_ternary_5trit_f32(
                pt_malformed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                Rm, Cm, 4,
            )
            require(rc_m >= 0, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "q2k_scalar":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 0)
            require(max_ulp_f32(ym, yq2k_ref_scalar) > 0, f"SURVIVING_MUTANT: {m_name}")
        elif kind == "q2k_simd":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 1)
            require(max_ulp_f32(ym, yq2k_ref_simd) > 0, f"SURVIVING_MUTANT: {m_name}")
        else:
            raise RuntimeError(f"Unknown mutant kind: {kind}")

        if req_simd:
            killed_simd.append(m_name)
        else:
            killed_scalar.append(m_name)

    scalar_total = sum(1 for _, _, _, req in SHC_MUTATIONS if not req)
    simd_total = sum(1 for _, _, _, req in SHC_MUTATIONS if req)
    require(len(killed_scalar) == scalar_total, f"Scalar mutants killed {len(killed_scalar)} != {scalar_total}")
    if simd_available:
        require(len(killed_simd) == simd_total and len(unavailable_names) == 0, "Incomplete SIMD mutant coverage")
    else:
        require(len(killed_simd) == 0 and len(unavailable_names) == simd_total, "Unexpected SIMD mutant state on scalar target")

    killed_all = killed_simd + killed_scalar
    return {
        "lut_1kib_bytes": 1024,
        "lut_1kib_sha256": lut_sha,
        "simd_avx512_vbmi_vnni_available": simd_available,
        "simd_coverage_status": "verified_avx512_vbmi_vnni" if simd_available else "unavailable_scalar_only_build",
        "malformed_ternary_codes_rejected": True,
        "multi_seed_5seed_verification": seed_records,
        "r5_scalar_mutants_killed": len(killed_scalar),
        "r5_scalar_mutants_total": scalar_total,
        "r5_simd_mutants_killed": len(killed_simd),
        "r5_simd_mutants_total": simd_total,
        "r5_mutants_killed": len(killed_all),
        "r5_mutants_applicable": len(killed_all),
        "r5_mutants_unavailable": len(unavailable_names),
        "r5_mutants_total": len(SHC_MUTATIONS),
        "r5_killed_names": killed_all,
        "r5_unavailable_names": unavailable_names,
    }


def compute_exact_scale2_footprints() -> Dict[str, Any]:
    """Exact byte-level audit of Scale-2 nominal buffer allocations (matched 32.4k vocab + 65.5k reference)."""
    core_shapes = [(1024, 1024), (256, 1024), (256, 1024), (1024, 1024), (2496, 1024), (2496, 1024), (1024, 2496)] * 6
    wb_shapes = [(64, 1024), (64, 1024), (64, 1024), (1024, 64)]
    mem_64k_shapes = [(512, 1024), (1024, 896), (65536, 896)]
    mem_32k_shapes = [(512, 1024), (1024, 896), (32400, 896)]

    # 1. Hone-0 v2 (2.00 bpw 600-cell+8 Core+Woodbury + 32,400-row 5-trit memory/vocab)
    v2_core_wb_b = sum(r * (c // 4) + r * 4 for r, c in (core_shapes + wb_shapes))
    v2_mem_b = sum(r * ((c + 4) // 5) + r * 4 for r, c in mem_32k_shapes)
    v2_total_b = v2_core_wb_b + v2_mem_b
    require(v2_total_b == 21966976, f"Hone-0 v2 bytes {v2_total_b} != 21,966,976")

    # 2. Matched-32.4k 5-trit ternary across all layers (like-for-like vocabulary with v2 & Q2_K)
    t32_total_b = sum(r * ((c + 4) // 5) + r * 4 for r, c in (core_shapes + wb_shapes + mem_32k_shapes))
    require(t32_total_b == 18881344, f"Matched-32k ternary bytes {t32_total_b} != 18,881,344")

    # 3. Unmatched 65.5k-vocab Hone-0 (1.60 bpw 5-trit ternary across all 122,159,104 weights)
    h0_64k_total_b = sum(r * ((c + 4) // 5) + r * 4 for r, c in (core_shapes + wb_shapes + mem_64k_shapes))
    require(h0_64k_total_b == 24978368, f"Hone-0 65k bytes {h0_64k_total_b} != 24,978,368")

    # 4. Q2_K (84 B / 256w) on matched 32.4k vocab AND unmatched 65.5k vocab
    q2k_core_wb_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes))
    q2k_matched_32k_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes + mem_32k_shapes))
    q2k_full_64k_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes + mem_64k_shapes))

    return {
        "reference_host_l3_nominal_bytes": 24 * 1048576,
        "reference_host_l3_nominal_mib": 24.0,
        "hone0_v2_600cell_core_wb_bytes": v2_core_wb_b,
        "hone0_v2_isobyte_total_bytes": v2_total_b,
        "hone0_v2_isobyte_total_mib": round(v2_total_b / 1048576.0, 6),
        "hone0_v2_below_24mib_nominal_l3": bool(v2_total_b < 24 * 1048576),
        "ternary_matched_32k_total_bytes": t32_total_b,
        "ternary_matched_32k_total_mib": round(t32_total_b / 1048576.0, 6),
        "hone0_ternary_unmatched_65k_total_bytes": h0_64k_total_b,
        "hone0_ternary_unmatched_65k_total_mib": round(h0_64k_total_b / 1048576.0, 6),
        "q2k_core_wb_bytes": q2k_core_wb_b,
        "q2k_matched_32k_total_bytes": q2k_matched_32k_b,
        "q2k_matched_32k_total_mib": round(q2k_matched_32k_b / 1048576.0, 6),
        "q2k_unmatched_65k_total_bytes": q2k_full_64k_b,
        "q2k_unmatched_65k_total_mib": round(q2k_full_64k_b / 1048576.0, 6),
    }


def run_scale2_c11_benchmarks(lib: ctypes.CDLL) -> Dict[str, Any]:
    """Synthetic 1T / 4T / 8T projection sweep across Scale-2 shapes (not end-to-end inference).

    Allocates randomly populated packed buffers without buffer aliasing and sweeps them
    sequentially against a fixed random activation vector. Does not include attention,
    softmax, KV cache, RoPE, RMSNorm, sampling, or hardware LLC/DRAM counters.
    """
    rng = np.random.Generator(np.random.PCG64(20261211))
    x_in = np.ascontiguousarray(rng.standard_normal(4096) * 0.4, dtype=np.float32)
    y_scratch = np.zeros(65536, dtype=np.float32)

    # 1. Individual synthetic Scale-2 core projection shapes
    layer_shapes = [
        ("attn_q_o_1024x1024", 1024, 1024),
        ("ffn_gate_up_2496x1024", 2496, 1024),
        ("ffn_down_1024x2496", 1024, 2496),
    ]
    per_shape_bench: Dict[str, Any] = {}
    for label, rows, cols in layer_shapes:
        p600 = np.ascontiguousarray(rng.integers(0, 256, size=(rows, cols // 4), dtype=np.uint8))
        s600 = np.full(rows, 0.015, dtype=np.float32)
        d600 = (ShcLayerDesc * 1)(ShcLayerDesc(rows, cols, SHC_FMT_600CELL_2BPW, cols // 4, p600.ctypes.data, s600.ctypes.data))

        pt = np.ascontiguousarray(rng.integers(0, 243, size=(rows, (cols + 4) // 5), dtype=np.uint8))
        st = np.full(rows, 0.025, dtype=np.float32)
        dt = (ShcLayerDesc * 1)(ShcLayerDesc(rows, cols, SHC_FMT_TERNARY_5TRIT, (cols + 4) // 5, pt.ctypes.data, st.ctypes.data))

        nb = (cols + 255) // 256
        pq2 = np.ascontiguousarray(rng.integers(0, 256, size=(rows, nb * 84), dtype=np.uint8))
        q2_v = pq2.reshape(rows, nb, 84)
        q2_v[:, :, 80:84] = 0x30
        dq2 = (ShcLayerDesc * 1)(ShcLayerDesc(rows, cols, SHC_FMT_Q2_K, nb * 84, pq2.ctypes.data, 0))

        shape_res: Dict[str, Any] = {
            "rows": rows,
            "cols": cols,
            "bytes_600cell_2bpw": rows * (cols // 4) + rows * 4,
            "bytes_ternary_5trit": rows * ((cols + 4) // 5) + rows * 4,
            "bytes_q2k": rows * nb * 84,
            "threads": {},
        }
        for nth in (1, 4, 8):
            us_600 = float(lib.shc_bench_layer_suite_us(d600, 1, x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 8, 35))
            us_tern = float(lib.shc_bench_layer_suite_us(dt, 1, x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 8, 35))
            us_q2k = float(lib.shc_bench_layer_suite_us(dq2, 1, x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 8, 35))
            require(us_600 > 0.0 and us_tern > 0.0 and us_q2k > 0.0, f"benchmark returned error on {label} {nth}T")
            shape_res["threads"][f"{nth}T"] = {
                "cell600_1kib_lut_median_us": round(us_600, 2),
                "hone0_ternary_5trit_median_us": round(us_tern, 2),
                "q2k_vnni_median_us": round(us_q2k, 2),
                "cell600_vs_ternary_speedup_x": round(us_tern / max(us_600, 1e-9), 3),
                "cell600_vs_q2k_speedup_x": round(us_q2k / max(us_600, 1e-9), 3),
                "cell600_effective_gw_per_s": round((rows * cols) / (us_600 * 1e3), 3),
            }
        per_shape_bench[label] = shape_res

    # 2. Multi-projection synthetic sweep with matched 32,400-row vocab across v2, ternary, and Q2_K
    #    plus an explicit unmatched 65,536-row ternary reference arm.
    core_wb_shapes = (
        [(1024, 1024), (256, 1024), (256, 1024), (1024, 1024), (2496, 1024), (2496, 1024), (1024, 2496)] * 6
        + [(64, 1024), (64, 1024), (64, 1024), (1024, 64)]
    )
    mem_v2_shapes = [(512, 1024), (1024, 896), (32400, 896)]
    mem_h0_65k_shapes = [(512, 1024), (1024, 896), (65536, 896)]

    def alloc_suite(specs: List[Tuple[int, int, int]]) -> Tuple[Any, List[Any], int]:
        arr = (ShcLayerDesc * len(specs))()
        keep = []
        tot_b = 0
        for i, (r, c, fmt) in enumerate(specs):
            if fmt == SHC_FMT_600CELL_2BPW:
                rb = c // 4
                p = np.ascontiguousarray(rng.integers(0, 256, size=(r, rb), dtype=np.uint8))
                s = np.full(r, 0.015, dtype=np.float32)
                tot_b += p.nbytes + s.nbytes
                keep.extend([p, s])
                arr[i] = ShcLayerDesc(r, c, fmt, rb, p.ctypes.data, s.ctypes.data)
            elif fmt == SHC_FMT_TERNARY_5TRIT:
                rb = (c + 4) // 5
                p = np.ascontiguousarray(rng.integers(0, 243, size=(r, rb), dtype=np.uint8))
                s = np.full(r, 0.025, dtype=np.float32)
                tot_b += p.nbytes + s.nbytes
                keep.extend([p, s])
                arr[i] = ShcLayerDesc(r, c, fmt, rb, p.ctypes.data, s.ctypes.data)
            else:
                nb = (c + 255) // 256
                rb = nb * 84
                p = np.ascontiguousarray(rng.integers(0, 256, size=(r, rb), dtype=np.uint8))
                p.reshape(r, nb, 84)[:, :, 80:84] = 0x30
                tot_b += p.nbytes
                keep.append(p)
                arr[i] = ShcLayerDesc(r, c, fmt, rb, p.ctypes.data, 0)
        return arr, keep, tot_b

    v2_specs = [(r, c, SHC_FMT_600CELL_2BPW) for r, c in core_wb_shapes] + [(r, c, SHC_FMT_TERNARY_5TRIT) for r, c in mem_v2_shapes]
    t32_specs = [(r, c, SHC_FMT_TERNARY_5TRIT) for r, c in (core_wb_shapes + mem_v2_shapes)]
    q2_specs = [(r, c, SHC_FMT_Q2_K) for r, c in (core_wb_shapes + mem_v2_shapes)]
    h0_65k_specs = [(r, c, SHC_FMT_TERNARY_5TRIT) for r, c in (core_wb_shapes + mem_h0_65k_shapes)]

    d_v2, keep_v2, b_v2 = alloc_suite(v2_specs)
    d_t32, keep_t32, b_t32 = alloc_suite(t32_specs)
    d_q2, keep_q2, b_q2 = alloc_suite(q2_specs)
    d_h0_65k, keep_h0_65k, b_h0_65k = alloc_suite(h0_65k_specs)
    require(b_v2 == 21966976, f"Physical Hone-0 v2 allocation {b_v2} != 21,966,976 B")
    require(b_t32 == 18881344, f"Physical matched-32k ternary allocation {b_t32} != 18,881,344 B")
    require(b_h0_65k == 24978368, f"Physical unmatched-65k ternary allocation {b_h0_65k} != 24,978,368 B")

    sweep_suite: Dict[str, Any] = {
        "matched_vocab_rows": 32400,
        "unmatched_reference_vocab_rows": 65536,
        "hone0_v2_32k_allocated_bytes": b_v2,
        "hone0_v2_32k_allocated_mib": round(b_v2 / 1048576.0, 4),
        "ternary_matched_32k_allocated_bytes": b_t32,
        "ternary_matched_32k_allocated_mib": round(b_t32 / 1048576.0, 4),
        "q2k_matched_32k_allocated_bytes": b_q2,
        "q2k_matched_32k_allocated_mib": round(b_q2 / 1048576.0, 4),
        "ternary_unmatched_65k_allocated_bytes": b_h0_65k,
        "ternary_unmatched_65k_allocated_mib": round(b_h0_65k / 1048576.0, 4),
        "threads": {},
    }
    for nth in (1, 4, 8):
        us_v2 = float(lib.shc_bench_layer_suite_us(d_v2, len(v2_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 6, 25))
        us_t32 = float(lib.shc_bench_layer_suite_us(d_t32, len(t32_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 6, 25))
        us_q2 = float(lib.shc_bench_layer_suite_us(d_q2, len(q2_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 6, 25))
        us_h0_65k = float(lib.shc_bench_layer_suite_us(d_h0_65k, len(h0_65k_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 6, 25))
        require(us_v2 > 0.0 and us_t32 > 0.0 and us_q2 > 0.0 and us_h0_65k > 0.0, f"sweep returned error at {nth}T")
        sweep_suite["threads"][f"{nth}T"] = {
            "hone0_v2_32k_median_us": round(us_v2, 2),
            "ternary_matched_32k_median_us": round(us_t32, 2),
            "q2k_matched_32k_median_us": round(us_q2, 2),
            "ternary_unmatched_65k_median_us": round(us_h0_65k, 2),
            "hone0_v2_vs_ternary_matched_32k_speedup_x": round(us_t32 / max(us_v2, 1e-9), 3),
            "hone0_v2_vs_q2k_matched_32k_speedup_x": round(us_q2 / max(us_v2, 1e-9), 3),
            "hone0_v2_vs_ternary_unmatched_65k_speedup_x": round(us_h0_65k / max(us_v2, 1e-9), 3),
            "hone0_v2_nominal_bandwidth_gb_s": round(b_v2 / (us_v2 * 1e3), 2),
        }
    del keep_v2, keep_t32, keep_q2, keep_h0_65k
    return {
        "benchmark_scope": "synthetic_random_projection_sweep_not_end_to_end_inference",
        "hardware_llc_dram_counters_measured": False,
        "avx512_vbmi_vnni_active": bool(lib.shc_has_avx512_vbmi_vnni()),
        "scale2_individual_layers": per_shape_bench,
        "scale2_synthetic_projection_sweep": sweep_suite,
        "peak_rss_kib": current_vmhwm_kib(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & benchmark C11 AVX-512 600-cell+8 1 KiB L1 LUT kernel.")
    ap.add_argument("--run-bench", action="store_true", help="Include wall-clock 1T/4T/8T synthetic projection sweep")
    ap.add_argument("--write-json", type=str, default="", help="Optional output JSON path")
    ap.add_argument("--scalar-only", action="store_true", help="Compile without AVX-512 to verify scalar-only target")
    ap.add_argument("--require-simd", action="store_true", help="Fail if AVX-512 VBMI+VNNI SIMD coverage is unavailable")
    args = ap.parse_args()

    require(not (args.scalar_only and args.require_simd), "--scalar-only and --require-simd are mutually exclusive")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", 'CPU-only execution requires CUDA_VISIBLE_DEVICES=""')

    with tempfile.TemporaryDirectory(prefix="shc_c11_") as td:
        tmpdir = Path(td)
        asan_ok = run_asan_ubsan_check(tmpdir, scalar_only=args.scalar_only)
        tsan_ok = run_tsan_check(tmpdir, scalar_only=args.scalar_only)
        lib = build_shc_lib(tmpdir / "libsixhundred_cell_c11.so", opt_flag="-O3", scalar_only=args.scalar_only)
        _, py_lut_i8 = build_python_600cell_1kib_lut()

        ver = verify_multi_seed_and_mutants(
            tmpdir, lib, py_lut_i8,
            scalar_only=args.scalar_only,
            require_simd=args.require_simd,
        )
        require(ver["r5_scalar_mutants_killed"] == ver["r5_scalar_mutants_total"], "Not all scalar/common mutants killed")
        footprints = compute_exact_scale2_footprints()

        cert_audit = None
        committed_cert = HERE / "results_sixhundred_cell_c11.json"
        if not args.run_bench and committed_cert.exists():
            cdata = json.loads(committed_cert.read_text(encoding="utf-8"))
            require(cdata["scale2_byte_footprints"]["hone0_v2_isobyte_total_bytes"] == 21966976, "cert v2 byte mismatch")
            require(cdata["scale2_byte_footprints"]["ternary_matched_32k_total_bytes"] == 18881344, "cert matched-32k ternary byte mismatch")
            require(cdata["verification"]["r5_scalar_mutants_killed"] == ver["r5_scalar_mutants_total"], "cert scalar mutant count mismatch")
            cert_audit = {
                "present": True,
                "sha256": hashlib.sha256(committed_cert.read_bytes()).hexdigest(),
            }

        payload: Dict[str, Any] = {
            "status": "PASS",
            "build_mode": "scalar_only" if args.scalar_only else ("simd_required" if args.require_simd else "native"),
            "c11_asan_ubsan_clean": asan_ok,
            "c11_tsan_concurrent_init_clean": tsan_ok,
            "zero_ulp_c11_vs_python_verified": True,
            "scale2_byte_footprints": footprints,
            "verification": ver,
        }
        if cert_audit is not None:
            payload["committed_benchmark_certificate"] = cert_audit
        if args.run_bench:
            payload["benchmarks"] = run_scale2_c11_benchmarks(lib)

        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["certificate_sha256"] = hashlib.sha256(canonical).hexdigest()
        txt = json.dumps(payload, indent=2, sort_keys=True)
        print(txt)
        if args.write_json:
            p = Path(args.write_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
