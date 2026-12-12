"""Standalone C11 AVX-512 VBMI+VNNI Verification, 5-Seed Quality & 0-ULP Oracle,
18-Mutant R5 Suite, and Scale-2 L3-Resident (20.949 MiB < 24 MiB L3) 1T/4T/8T Benchmark
for Hone-0 v2 600-Cell+8 (1 B / 4D = 2.0000 bpw, 1 KiB L1 LUT).

Deterministic byte-identical JSON output in default verification mode across:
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
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


HERE = Path(__file__).resolve().parent

SHC_FMT_600CELL_2BPW  = 1
SHC_FMT_TERNARY_5TRIT = 2
SHC_FMT_Q2_K          = 3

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
# C11 Build, ASan+UBSan Standalone Harness & Ctypes Binding                    #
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

    require(lib.shc_init() == 0, "shc_init failed")
    return lib


def build_shc_lib(out_so: Path, c_source: Optional[Path] = None, opt_flag: str = "-O3") -> ctypes.CDLL:
    src = c_source if c_source is not None else (HERE / "sixhundred_cell_c11.c")
    cmd = [
        "gcc", "-std=c11", opt_flag, "-march=native", "-ffp-contract=off",
        "-Wall", "-Wextra", "-Werror", "-pthread", "-shared", "-fPIC",
        "-I", str(HERE), str(src), "-o", str(out_so), "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        res = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(res.returncode == 0, f"sixhundred_cell_c11 compile failed: {res.stderr}")
    return bind_shc_lib(out_so)


def run_asan_ubsan_check(tmpdir: Path) -> bool:
    c_src = HERE / "sixhundred_cell_c11.c"
    harness = tmpdir / "asan_shc.c"
    exe = tmpdir / "asan_shc"
    harness.write_text(
        '#include "sixhundred_cell_c11.h"\n'
        '#include <stdlib.h>\n'
        'int main(void) {\n'
        '    if (shc_init() != 0) return 1;\n'
        '    const int R = 67, C = 2496; /* non-multiple of 4 rows AND non-multiple of 256 cols! */\n'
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
        '    uint8_t *pt = (uint8_t *)malloc((size_t)(R * ((C + 4) / 5)));\n'
        '    float *st = (float *)malloc((size_t)R * sizeof(float));\n'
        '    if (shc_encode_ternary_5trit(W, R, C, pt, st) != 0) return 7;\n'
        '    if (shc_gemv_ternary_5trit_f32(pt, st, x, y, R, C, 4) != 0) return 8;\n'
        '    int nb = (C + 255) / 256;\n'
        '    shc_block_q2_K *bq2 = (shc_block_q2_K *)malloc((size_t)(R * nb) * sizeof(shc_block_q2_K));\n'
        '    shc_block_q8_K *bq8 = (shc_block_q8_K *)malloc((size_t)nb * sizeof(shc_block_q8_K));\n'
        '    if (shc_encode_q2k(W, R, C, bq2) != 0) return 9;\n'
        '    if (shc_quantize_act_q8k(x, C, bq8) != 0) return 10;\n'
        '    if (shc_gemv_q2k_q8k(bq2, bq8, y, R, C, 4, 1) != 0) return 11;\n'
        '    free(bq2); free(bq8); free(pt); free(st); free(p600); free(s600); free(xq);\n'
        '    free(deq); free(y); free(x); free(W);\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    cmd = [
        "gcc", "-std=c11", "-O2", "-march=native", "-ffp-contract=off",
        "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
        "-Wall", "-Wextra", "-Werror", "-pthread", "-I", str(HERE),
        str(harness), str(c_src), "-o", str(exe), "-lm",
    ]
    rc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if rc.returncode != 0:
        cmd_fb = [x for x in cmd if x != "-march=native"]
        rc = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
        require(rc.returncode == 0, f"ASan+UBSan compile failed: {rc.stderr}")
    rx = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    require(rx.returncode == 0, f"ASan+UBSan run failed (rc={rx.returncode}): {rx.stderr}")
    return True


# ============================================================================ #
# 18-Mutant R5 Verification Suite                                              #
# ============================================================================ #

SHC_MUTATIONS: List[Tuple[str, List[Tuple[str, str]], str]] = [
    (
        "M01_vbmi_hi_gain_blend_swap",
        [
            ("__m512i w_u8 = _mm512_mask_blend_epi8((hi_m), w_lo, w_hi);", "__m512i w_u8 = _mm512_mask_blend_epi8((hi_m), w_hi, w_lo);"),
            ("int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g) {\n            const int8_t *qi = g_lut_i8[p_row[g]];",
             "int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g) {\n            const int8_t *qi = g_lut_i8[p_row[g] ^ 0x80u];"),
        ],
        "600cell",
    ),
    (
        "M02_vbmi_plane1_lut_corrupt",
        [
            ("g_lut_u8_p[k][code]    = (uint8_t)(qi + 128L);", "g_lut_u8_p[k][code]    = (uint8_t)((k == 1 ? 0L : qi) + 128L);"),
            ("+ (int32_t)qi[1] * (int32_t)x_q[4 * g + 1]", "+ 0 * (int32_t)x_q[4 * g + 1]"),
        ],
        "600cell",
    ),
    (
        "M03_vbmi_plane2_lut_corrupt",
        [
            ("out->x_plane[2][g] = v2;", "out->x_plane[2][g] = v0;"),
            ("+ (int32_t)qi[2] * (int32_t)x_q[4 * g + 2]", "+ (int32_t)qi[2] * (int32_t)x_q[4 * g + 0]"),
        ],
        "600cell",
    ),
    (
        "M04_vbmi_plane3_lut_corrupt",
        [
            ("out->x_plane[3][g] = v3;", "out->x_plane[3][g] = (int8_t)(-v3);"),
            ("+ (int32_t)qi[3] * (int32_t)x_q[4 * g + 3]", "- (int32_t)qi[3] * (int32_t)x_q[4 * g + 3]"),
        ],
        "600cell",
    ),
    (
        "M05_vnni_bias_128_corrupt",
        [
            ("const int32_t bias_corr   = 128 * xp->x_sum;", "const int32_t bias_corr   = 64 * xp->x_sum;"),
            ("y[r] = (row_scales[r] * x_scale) * (float)dot;", "y[r] = (row_scales[r] * x_scale) * (float)(dot + 64);"),
        ],
        "600cell",
    ),
    (
        "M06_tail_mask_truncation",
        [
            ("const __mmask64 tail_mask = (tail_rem > 0) ? ((1ULL << tail_rem) - 1ULL) : 0ULL;",
             "const __mmask64 tail_mask = 0ULL;"),
            ("int32_t dot = 0;\n        for (int g = 0; g < n_grp; ++g)",
             "int32_t dot = 0;\n        for (int g = 0; g < (n_grp / 64) * 64; ++g)"),
        ],
        "600cell",
    ),
    (
        "M07_chi4_gain0_corrupt",
        [
            ("static const double G_CHI4_GAINS[2] = {1.356056, 2.430043};",
             "static const double G_CHI4_GAINS[2] = {0.756056, 2.430043};"),
        ],
        "lut_sha",
    ),
    (
        "M08_chi4_gain1_corrupt",
        [
            ("static const double G_CHI4_GAINS[2] = {1.356056, 2.430043};",
             "static const double G_CHI4_GAINS[2] = {1.356056, 1.430043};"),
        ],
        "lut_sha",
    ),
    (
        "M09_600cell_golden_phi_corrupt",
        [
            ("const double phi     = 0.5 * (1.0 + s5);", "const double phi     = 0.5 * (1.0 + 2.0);"),
        ],
        "lut_sha",
    ),
    (
        "M10_120cell_deep_hole_corrupt",
        [
            ("const double a = 7.0 + 3.0 * s5;", "const double a = 3.0 + 3.0 * s5;"),
        ],
        "lut_sha",
    ),
    (
        "M11_q_scale_52_corrupt",
        [
            ("static const double G_Q_SCALE       = 52.0;", "static const double G_Q_SCALE       = 32.0;"),
        ],
        "lut_sha",
    ),
    (
        "M12_act_i8_scale_divisor_corrupt",
        [
            ("*out_scale = amax / 127.0f;", "*out_scale = amax / 63.0f;"),
        ],
        "act_i8",
    ),
    (
        "M13_4row_unroll_row3_scale_bug",
        [
            ("y[r + 3] = (row_scales[r + 3] * x_sc) * (float)(_mm512_reduce_add_epi32(acc3) - bias_corr);",
             "y[r + 3] = (row_scales[r + 0] * x_sc) * (float)(_mm512_reduce_add_epi32(acc3) - bias_corr);"),
            ("for (int r = r_begin; r < r_end; ++r) {\n        const uint8_t *p_row = packed + (size_t)r * (size_t)n_grp;",
             "for (int r = r_begin; r < r_end; ++r) {\n        const uint8_t *p_row = packed + (size_t)r_begin * (size_t)n_grp;"),
        ],
        "600cell",
    ),
    (
        "M14_encoder_gain_bit_invert",
        [
            ("int gb = (best_dot >= mid_gain) ? 1 : 0;", "int gb = (best_dot >= mid_gain) ? 0 : 1;"),
        ],
        "mse_600cell",
    ),
    (
        "M15_ternary_base3_radix_corrupt",
        [
            ("float c0[3] = {-v0, 0.0f, v0};", "float c0[3] = {v0, 0.0f, v0};"),
        ],
        "ternary",
    ),
    (
        "M16_ternary_row_scale_sign_flip",
        [
            ("for (int r = r_begin; r < r_end; ++r) y[r] = y[r] * row_scales[r];",
             "for (int r = r_begin; r < r_end; ++r) y[r] = y[r] * (-row_scales[r]);"),
        ],
        "ternary",
    ),
    (
        "M17_q2k_min_subtraction_flip",
        [
            ("row_sum = row_sum + (pos_t - min_t);", "row_sum = row_sum + (pos_t + min_t);"),
        ],
        "q2k",
    ),
    (
        "M18_q2k_4bit_scale_mask_corrupt",
        [
            ("_mm_set1_epi8(0x0F)", "_mm_set1_epi8(0x03)"),
            ("int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x0Fu);",
             "int32_t s0 = (int32_t)(wb->scales[8 * half + 2 * s] & 0x03u);"),
        ],
        "q2k",
    ),
]


def verify_multi_seed_and_mutants(tmpdir: Path, lib: ctypes.CDLL, py_lut_i8: np.ndarray) -> Dict[str, Any]:
    c_lut = np.ctypeslib.as_array(lib.shc_get_lut_i8(), shape=(256, 4)).copy()
    require(bool(np.array_equal(py_lut_i8, c_lut)), "1 KiB 600-cell+8 LUT mismatch between Python and C11")
    lut_sha = hashlib.sha256(py_lut_i8.tobytes()).hexdigest()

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

            # 1. 0-ULP parity across Python oracle, C11 scalar, and C11 AVX-512 (1T, 4T, 8T)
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
            lib.shc_dequantize_600cell(
                p600.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                s600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rows, cols, deq_600.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            mse_600_list.append(float(np.mean(np.sum((w_f64 - deq_600.astype(np.float64)) ** 2, axis=1))))

            pt = np.empty((rows, (cols + 4) // 5), dtype=np.uint8)
            st = np.empty(rows, dtype=np.float32)
            lib.shc_encode_ternary_5trit(
                w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rows, cols,
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            deq_t = np.empty((rows, cols), dtype=np.float32)
            lib.shc_dequantize_ternary_5trit(
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                st.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                rows, cols, deq_t.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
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
            lib.shc_encode_q2k(w_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), rows, cols, bq2)
            deq_q2k = np.empty((rows, cols), dtype=np.float32)
            lib.shc_dequantize_q2k(bq2, rows, cols, deq_q2k.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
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

    # Run 18-mutant R5 suite in parallel
    c_src_text = (HERE / "sixhundred_cell_c11.c").read_text(encoding="utf-8")
    mut_jobs = []
    for idx, (m_name, edits, kind) in enumerate(SHC_MUTATIONS):
        mut_text = c_src_text
        for old, new in edits:
            require(mut_text.count(old) == 1, f"Mutation {m_name} target count != 1: {old}")
            mut_text = mut_text.replace(old, new, 1)
        mc = tmpdir / f"shc_mut_{idx:02d}.c"
        mso = tmpdir / f"shc_mut_{idx:02d}.so"
        mc.write_text(mut_text, encoding="utf-8")
        mut_jobs.append((m_name, kind, mc, mso))

    def _compile_one(j_t: Tuple[str, str, Path, Path]) -> Path:
        _, _, mc, mso = j_t
        build_shc_lib(mso, c_source=mc, opt_flag="-O1")
        return mso

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_compile_one, mut_jobs))

    # Prepare deterministic probe tensors for mutant killing (`cols = 2496` exercises both full ZMM & tail_rem=48!)
    rng_m = np.random.Generator(np.random.PCG64(77777))
    Rm, Cm = 32, 2496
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

    nb_m = (Cm + 255) // 256
    bq2_ref = (ShcBlockQ2K * (Rm * nb_m))()
    bq8_ref = (ShcBlockQ8K * nb_m)()
    yq2k_ref = np.empty(Rm, dtype=np.float32)
    lib.shc_encode_q2k(Wm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, bq2_ref)
    lib.shc_quantize_act_q8k(xm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Cm, bq8_ref)
    lib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, yq2k_ref.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 1)

    killed: List[str] = []
    for m_name, kind, _, mso in mut_jobs:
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
        elif kind == "600cell":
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
        elif kind == "q2k":
            ym = np.empty(Rm, dtype=np.float32)
            mlib.shc_gemv_q2k_q8k(bq2_ref, bq8_ref, ym.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Rm, Cm, 4, 1)
            require(max_ulp_f32(ym, yq2k_ref) > 0, f"SURVIVING_MUTANT: {m_name}")
        killed.append(m_name)

    return {
        "lut_1kib_bytes": 1024,
        "lut_1kib_sha256": lut_sha,
        "multi_seed_5seed_verification": seed_records,
        "r5_mutants_killed": len(killed),
        "r5_mutants_total": len(SHC_MUTATIONS),
        "r5_killed_names": killed,
    }


def compute_exact_scale2_footprints() -> Dict[str, Any]:
    """Exact byte-level audit of Scale-2 Hone-0 (23.821 MiB) vs Hone-0 v2 (20.949 MiB < 24 MiB L3) vs Q2_K."""
    core_shapes = [(1024, 1024), (256, 1024), (256, 1024), (1024, 1024), (2496, 1024), (2496, 1024), (1024, 2496)] * 6
    wb_shapes = [(64, 1024), (64, 1024), (64, 1024), (1024, 64)]
    mem_64k_shapes = [(512, 1024), (1024, 896), (65536, 896)]
    mem_32k_shapes = [(512, 1024), (1024, 896), (32400, 896)]

    # 1. Hone-0 v2 Iso-Byte (2.00 bpw 600-cell+8 Core+Woodbury + 32,400-slot 5-trit memory)
    v2_core_wb_b = sum(r * (c // 4) + r * 4 for r, c in (core_shapes + wb_shapes))
    v2_mem_b = sum(r * ((c + 4) // 5) + r * 4 for r, c in mem_32k_shapes)
    v2_total_b = v2_core_wb_b + v2_mem_b
    require(v2_total_b == 21966976, f"Hone-0 v2 bytes {v2_total_b} != 21,966,976")

    # 2. Stock Hone-0 (1.60 bpw 5-trit ternary across all 122,159,104 weights)
    h0_total_b = sum(r * ((c + 4) // 5) + r * 4 for r, c in (core_shapes + wb_shapes + mem_64k_shapes))
    require(h0_total_b == 24978368, f"Hone-0 bytes {h0_total_b} != 24,978,368")

    # 3. Stock Q2_K (84 B / 256w) on matched Core+Woodbury+32k-mem AND on full 64k-mem
    q2k_core_wb_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes))
    q2k_matched_32k_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes + mem_32k_shapes))
    q2k_full_64k_b = sum(r * ((c + 255) // 256) * 84 for r, c in (core_shapes + wb_shapes + mem_64k_shapes))

    return {
        "l3_cache_capacity_bytes": 24 * 1048576,
        "l3_cache_capacity_mib": 24.0,
        "hone0_v2_600cell_core_wb_bytes": v2_core_wb_b,
        "hone0_v2_isobyte_total_bytes": v2_total_b,
        "hone0_v2_isobyte_total_mib": round(v2_total_b / 1048576.0, 6),
        "hone0_v2_fits_24mib_l3": bool(v2_total_b < 24 * 1048576),
        "hone0_ternary_total_bytes": h0_total_b,
        "hone0_ternary_total_mib": round(h0_total_b / 1048576.0, 6),
        "q2k_core_wb_bytes": q2k_core_wb_b,
        "q2k_matched_32k_total_bytes": q2k_matched_32k_b,
        "q2k_matched_32k_total_mib": round(q2k_matched_32k_b / 1048576.0, 6),
        "q2k_full_64k_total_bytes": q2k_full_64k_b,
        "q2k_full_64k_total_mib": round(q2k_full_64k_b / 1048576.0, 6),
    }


def run_scale2_c11_benchmarks(lib: ctypes.CDLL) -> Dict[str, Any]:
    """Benchmark 1T / 4T / 8T latency & throughput on Scale-2 layer shapes and full 20.949 MiB L3 footprint."""
    rng = np.random.Generator(np.random.PCG64(20261211))
    x_in = np.ascontiguousarray(rng.standard_normal(4096) * 0.4, dtype=np.float32)
    y_scratch = np.zeros(65536, dtype=np.float32)

    # 1. Individual Scale-2 Core Layer Shapes (600-cell+8 2.00 bpw vs Ternary 5-trit vs Q2_K)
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
        # Clamp FP16 exponents inside synthetic Q2_K superblocks to clean normal range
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
            shape_res["threads"][f"{nth}T"] = {
                "cell600_1kib_lut_median_us": round(us_600, 2),
                "hone0_ternary_5trit_median_us": round(us_tern, 2),
                "q2k_vnni_median_us": round(us_q2k, 2),
                "cell600_vs_ternary_speedup_x": round(us_tern / max(us_600, 1e-9), 3),
                "cell600_vs_q2k_speedup_x": round(us_q2k / max(us_600, 1e-9), 3),
                "cell600_effective_gw_per_s": round((rows * cols) / (us_600 * 1e3), 3),
            }
        per_shape_bench[label] = shape_res

    # 2. Full Physical Scale-2 Footprint Benchmark (Allocated without aliasing to test real 24 MiB L3 residency!)
    core_wb_shapes = (
        [(1024, 1024), (256, 1024), (256, 1024), (1024, 1024), (2496, 1024), (2496, 1024), (1024, 2496)] * 6
        + [(64, 1024), (64, 1024), (64, 1024), (1024, 64)]
    )
    mem_v2_shapes = [(512, 1024), (1024, 896), (32400, 896)]
    mem_h0_shapes = [(512, 1024), (1024, 896), (65536, 896)]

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
    h0_specs = [(r, c, SHC_FMT_TERNARY_5TRIT) for r, c in (core_wb_shapes + mem_h0_shapes)]
    q2_specs = [(r, c, SHC_FMT_Q2_K) for r, c in (core_wb_shapes + mem_v2_shapes)]

    d_v2, keep_v2, b_v2 = alloc_suite(v2_specs)
    d_h0, keep_h0, b_h0 = alloc_suite(h0_specs)
    d_q2, keep_q2, b_q2 = alloc_suite(q2_specs)
    require(b_v2 == 21966976, f"Physical Hone-0 v2 allocation {b_v2} != 21,966,976 B (20.949 MiB)")
    require(b_h0 == 24978368, f"Physical Hone-0 allocation {b_h0} != 24,978,368 B (23.821 MiB)")

    full_l3_suite: Dict[str, Any] = {
        "hone0_v2_allocated_bytes": b_v2,
        "hone0_v2_allocated_mib": round(b_v2 / 1048576.0, 4),
        "hone0_ternary_allocated_bytes": b_h0,
        "hone0_ternary_allocated_mib": round(b_h0 / 1048576.0, 4),
        "q2k_matched_allocated_bytes": b_q2,
        "q2k_matched_allocated_mib": round(b_q2 / 1048576.0, 4),
        "threads": {},
    }
    for nth in (1, 4, 8):
        us_v2 = float(lib.shc_bench_layer_suite_us(d_v2, len(v2_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 4, 15))
        us_h0 = float(lib.shc_bench_layer_suite_us(d_h0, len(h0_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 4, 15))
        us_q2 = float(lib.shc_bench_layer_suite_us(d_q2, len(q2_specs), x_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), y_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth, 1, 4, 15))
        full_l3_suite["threads"][f"{nth}T"] = {
            "hone0_v2_20p95mib_l3_median_us": round(us_v2, 2),
            "hone0_23p82mib_ternary_median_us": round(us_h0, 2),
            "q2k_30p44mib_l3_spill_median_us": round(us_q2, 2),
            "hone0_v2_vs_hone0_speedup_x": round(us_h0 / max(us_v2, 1e-9), 3),
            "hone0_v2_vs_q2k_speedup_x": round(us_q2 / max(us_v2, 1e-9), 3),
            "hone0_v2_effective_bandwidth_gb_s": round(b_v2 / (us_v2 * 1e3), 2),
        }
    del keep_v2, keep_h0, keep_q2
    return {
        "avx512_vbmi_vnni_active": bool(lib.shc_has_avx512_vbmi_vnni()),
        "scale2_individual_layers": per_shape_bench,
        "scale2_full_20p949mib_l3_pass": full_l3_suite,
        "peak_rss_kib": current_vmhwm_kib(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify & benchmark C11 AVX-512 600-cell+8 1 KiB L1 LUT kernel.")
    ap.add_argument("--run-bench", action="store_true", help="Include wall-clock 1T/4T/8T Scale-2 L3 benchmarks")
    ap.add_argument("--write-json", type=str, default="", help="Optional output JSON path")
    args = ap.parse_args()

    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", 'CPU-only execution requires CUDA_VISIBLE_DEVICES=""')

    with tempfile.TemporaryDirectory(prefix="shc_c11_") as td:
        tmpdir = Path(td)
        asan_ok = run_asan_ubsan_check(tmpdir)
        lib = build_shc_lib(tmpdir / "libsixhundred_cell_c11.so", opt_flag="-O3")
        _, py_lut_i8 = build_python_600cell_1kib_lut()

        ver = verify_multi_seed_and_mutants(tmpdir, lib, py_lut_i8)
        require(ver["r5_mutants_killed"] >= 15, f"Expected >=15 R5 mutants killed, got {ver['r5_mutants_killed']}")
        footprints = compute_exact_scale2_footprints()

        cert_audit = None
        committed_cert = HERE / "results_sixhundred_cell_c11.json"
        if not args.run_bench and committed_cert.exists():
            cdata = json.loads(committed_cert.read_text(encoding="utf-8"))
            require(cdata["scale2_byte_footprints"]["hone0_v2_isobyte_total_bytes"] == 21966976, "cert byte mismatch")
            require(cdata["verification"]["r5_mutants_killed"] >= 15, "cert mutant count < 15")
            cert_audit = {
                "present": True,
                "sha256": hashlib.sha256(committed_cert.read_bytes()).hexdigest(),
            }

        payload: Dict[str, Any] = {
            "status": "PASS",
            "c11_asan_ubsan_clean": asan_ok,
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
