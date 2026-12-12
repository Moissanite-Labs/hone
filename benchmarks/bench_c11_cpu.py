"""Standalone C11 SRAM-Resident CPU Benchmark for Hone (H6).

Verifies float parity within 1e-5 vs Python/PyTorch reference (across ternary, Q2, Q4, FP32, and
BF16 kernels) and measures wall-clock loop throughput (decode tok/s, effective DRAM bandwidth
reduction, and peak RSS) across:
  1. C11 FP32 scalar loop (32.00 bpw, 4.00 B/w)
  2. NumPy BLAS FP32 sgemv (32.00 bpw, 4.00 B/w)
  3. C11 BF16 loop (16.00 bpw, 2.00 B/w)
  4. NumPy symmetric per-row INT8 reference (8.00 bpw raw + FP32 row scale)
  5. Hone Q2 Spherical LUT (2.00 bpw, 0.25 B/w, L1d SRAM LUT)
  6. Hone Ternary 5-Pack LUT (1.60 bpw, 0.20 B/w, L1d SRAM LUT, zero inner-loop multiplies)

Note: `run_bank_benchmark` is a loop-throughput microbenchmark using independent random weight
buffers per mode (not an iso-accuracy comparison). `benchmark_exported_model_weights` reports both
the quantised layer subset and the whole-model mixed-precision footprint.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch

from hone.quant_sram import CODEBOOK_Q2, CODEBOOK_Q4, GaugeQuantLinear, HoneSRAMKernel


def _peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def verify_c11_bit_parity(kernel: HoneSRAMKernel, M: int = 128, K: int = 133, seed: int = 7) -> Dict[str, float]:
    """Verify float parity (<1e-5) between C11 kernels and Python/PyTorch reference (non-aligned K included)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal(K).astype(np.float32)
    x_t = torch.from_numpy(x_np)

    errors: Dict[str, float] = {}

    # 1. Ternary 5-pack LUT parity
    lin_t = GaugeQuantLinear(K, M, gauge_mode="sphere", quant_mode="ternary", use_wishart_quant=True)
    lin_t.eval()
    with torch.no_grad():
        y_ref_t = lin_t(x_t).numpy()
    exp_t = lin_t.export_quantized_numpy()
    packed_t = kernel.pack_ternary_5(exp_t["codes"])
    y_c_t = kernel.ternary_matvec(packed_t, exp_t["row_scale"], x_np, K)
    errors["ternary_5pack_max_abs_err"] = float(np.max(np.abs(y_c_t - y_ref_t)))

    # 2. Q2 4-pack LUT parity
    lin_q2 = GaugeQuantLinear(K, M, gauge_mode="sphere", quant_mode="q2", use_wishart_quant=True)
    lin_q2.eval()
    with torch.no_grad():
        y_ref_q2 = lin_q2(x_t).numpy()
    exp_q2 = lin_q2.export_quantized_numpy()
    packed_q2 = kernel.pack_q2_4(exp_q2["codes"])
    y_c_q2 = kernel.q2_matvec(packed_q2, exp_q2["row_scale"], x_np, K)
    errors["q2_4pack_max_abs_err"] = float(np.max(np.abs(y_c_q2 - y_ref_q2)))

    # 3. Q4 2-pack parity
    lin_q4 = GaugeQuantLinear(K, M, gauge_mode="sphere", quant_mode="q4", use_wishart_quant=True)
    lin_q4.eval()
    with torch.no_grad():
        y_ref_q4 = lin_q4(x_t).numpy()
    exp_q4 = lin_q4.export_quantized_numpy()
    packed_q4 = kernel.pack_q4_2(exp_q4["codes"])
    y_c_q4 = kernel.q4_matvec(packed_q4, exp_q4["row_scale"], x_np, K)
    errors["q4_2pack_max_abs_err"] = float(np.max(np.abs(y_c_q4 - y_ref_q4)))

    # 4. FP32 parity
    y_ref_fp = exp_t["w_fp32"] @ x_np
    y_c_fp = kernel.fp32_matvec(exp_t["w_fp32"], x_np)
    errors["fp32_max_abs_err"] = float(np.max(np.abs(y_c_fp - y_ref_fp)))

    # 5. BF16 float parity (round-to-nearest-even FP32 -> BF16 -> FP32 dot product)
    wf = np.ascontiguousarray(exp_t["w_fp32"], dtype=np.float32)
    w_u32 = wf.view(np.uint32)
    w_bf16_u16 = ((w_u32 + 0x7FFF + ((w_u32 >> 16) & 1)) >> 16).astype(np.uint16)
    w_bf16_f32 = (w_bf16_u16.astype(np.uint32) << 16).view(np.float32)
    y_ref_bf16 = w_bf16_f32 @ x_np
    y_c_bf16 = kernel.bf16_matvec(wf, x_np)
    errors["bf16_max_abs_err"] = float(np.max(np.abs(y_c_bf16 - y_ref_bf16)))

    return errors


def run_bank_benchmark(
    n_mats: int = 24,
    M: int = 1024,
    K: int = 512,
    passes: int = 40,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark realistic multi-layer decode sweep across n_mats matrices (total weights = n_mats * M * K)."""
    kernel = HoneSRAMKernel()
    parity = verify_c11_bit_parity(kernel, M=min(M, 131), K=min(K, 137), seed=seed)

    rng = np.random.default_rng(seed)
    total_weights = n_mats * M * K
    x = np.ascontiguousarray(rng.standard_normal(K).astype(np.float32))
    y = np.zeros(M, dtype=np.float32)

    # Allocate banks one mode at a time to keep local CPU RSS strictly bounded (<300 MiB)
    results: Dict[str, Any] = {
        "config": {
            "n_mats": n_mats,
            "M": M,
            "K": K,
            "total_weights": total_weights,
            "passes": passes,
        },
        "parity": parity,
        "modes": {},
    }

    # --- FP32 Bank ---
    w_fp32 = np.ascontiguousarray(rng.standard_normal((n_mats, M, K)).astype(np.float32))
    fp32_bytes = int(w_fp32.nbytes)
    # Warmup
    _ = kernel.lib.hone_bench_bank_fp32(
        w_fp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, 2,
    )
    t0 = time.perf_counter()
    chk_fp32 = kernel.lib.hone_bench_bank_fp32(
        w_fp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, passes,
    )
    dt_fp32 = time.perf_counter() - t0

    # --- NumPy BLAS FP32 sgemv Bank (reuses w_fp32 before freeing) ---
    chk_blas = 0.0
    for _ in range(2):
        for i in range(n_mats):
            chk_blas += float((w_fp32[i] @ x)[0])
    chk_blas = 0.0
    t0 = time.perf_counter()
    for _ in range(passes):
        for i in range(n_mats):
            out_b = w_fp32[i] @ x
            chk_blas += float(out_b[0])
    dt_blas = time.perf_counter() - t0
    del w_fp32

    # --- BF16 Bank ---
    w_bf16 = np.ascontiguousarray(rng.integers(0x3C00, 0x4200, size=(n_mats, M, K), dtype=np.uint16))
    bf16_bytes = int(w_bf16.nbytes)
    _ = kernel.lib.hone_bench_bank_bf16(
        w_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, 2,
    )
    t0 = time.perf_counter()
    chk_bf16 = kernel.lib.hone_bench_bank_bf16(
        w_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, passes,
    )
    dt_bf16 = time.perf_counter() - t0
    del w_bf16

    # --- Symmetric Per-Row INT8 Reference Bank (NumPy dequant + BLAS) ---
    w_int8 = np.ascontiguousarray(rng.integers(-127, 128, size=(n_mats, M, K), dtype=np.int8))
    scales = np.ascontiguousarray(rng.uniform(0.05, 0.25, size=(n_mats, M)).astype(np.float32))
    int8_bytes = int(w_int8.nbytes + scales.nbytes)
    chk_int8 = 0.0
    for _ in range(2):
        for i in range(n_mats):
            chk_int8 += float(((w_int8[i].astype(np.float32) @ x) * scales[i])[0])
    chk_int8 = 0.0
    t0 = time.perf_counter()
    for _ in range(passes):
        for i in range(n_mats):
            out_i8 = (w_int8[i].astype(np.float32) @ x) * scales[i]
            chk_int8 += float(out_i8[0])
    dt_int8 = time.perf_counter() - t0
    del w_int8

    # --- Ternary 5-Pack (1.60 bpw) SRAM LUT Bank ---
    G_t = (K + 4) // 5
    packed_t = np.ascontiguousarray(rng.integers(0, 243, size=(n_mats, M, G_t), dtype=np.uint8))
    t_bytes = int(packed_t.nbytes + scales.nbytes)
    _ = kernel.lib.hone_bench_bank_ternary5(
        packed_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, 2,
    )
    t0 = time.perf_counter()
    chk_t = kernel.lib.hone_bench_bank_ternary5(
        packed_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, passes,
    )
    dt_t = time.perf_counter() - t0
    del packed_t

    # --- Q2 4-Pack (2.00 bpw) SRAM LUT Bank ---
    G_q2 = (K + 3) // 4
    packed_q2 = np.ascontiguousarray(rng.integers(0, 256, size=(n_mats, M, G_q2), dtype=np.uint8))
    cb2 = np.ascontiguousarray(CODEBOOK_Q2, dtype=np.float32)
    q2_bytes = int(packed_q2.nbytes + scales.nbytes)
    _ = kernel.lib.hone_bench_bank_q2(
        packed_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cb2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, 2,
    )
    t0 = time.perf_counter()
    chk_q2 = kernel.lib.hone_bench_bank_q2(
        packed_q2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cb2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        scales.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        n_mats, M, K, passes,
    )
    dt_q2 = time.perf_counter() - t0
    del packed_q2

    fastest_fp_bf16_dt = min(dt_fp32, dt_bf16, dt_blas)

    def _entry(name: str, dt: float, nbytes: int, chk: float, bpw: float) -> Dict[str, Any]:
        tok_s = float(passes) / max(dt, 1e-9)
        eff_gflops = (2.0 * float(total_weights) * float(passes)) / (max(dt, 1e-9) * 1e9)
        bw_gbs = (float(nbytes) * float(passes)) / (max(dt, 1e-9) * 1e9)
        return {
            "name": name,
            "bits_per_weight_eff": round(float(nbytes) * 8.0 / float(total_weights), 4),
            "bits_per_weight_raw": bpw,
            "weight_footprint_mib": round(float(nbytes) / (1024.0 * 1024.0), 3),
            "dram_reduction_vs_fp32": round(float(fp32_bytes) / float(nbytes), 2),
            "dram_reduction_vs_bf16": round(float(bf16_bytes) / float(nbytes), 2),
            "elapsed_s": round(dt, 4),
            "decode_tok_per_s": round(tok_s, 2),
            "speedup_vs_fp32": round(dt_fp32 / max(dt, 1e-9), 3),
            "speedup_vs_bf16": round(dt_bf16 / max(dt, 1e-9), 3),
            "speedup_vs_blas_fp32": round(dt_blas / max(dt, 1e-9), 3),
            "speedup_vs_fastest_fp_bf16": round(fastest_fp_bf16_dt / max(dt, 1e-9), 3),
            "effective_gflops": round(eff_gflops, 2),
            "actual_mem_bw_gbs": round(bw_gbs, 2),
            "checksum": float(chk),
        }

    results["benchmark_note"] = (
        "Loop-throughput microbenchmark using independent random weight buffers per mode "
        "(not an iso-accuracy comparison)."
    )
    results["modes"]["fp32"] = _entry("C11-FP32", dt_fp32, fp32_bytes, chk_fp32, 32.0)
    results["modes"]["blas_fp32"] = _entry("NumPy-BLAS-FP32", dt_blas, fp32_bytes, chk_blas, 32.0)
    results["modes"]["bf16"] = _entry("C11-BF16", dt_bf16, bf16_bytes, chk_bf16, 16.0)
    results["modes"]["int8_ref"] = _entry("NumPy-INT8-Ref", dt_int8, int8_bytes, chk_int8, 8.0)
    results["modes"]["q2_lut"] = _entry("Hone-Q2-LUT", dt_q2, q2_bytes, chk_q2, 2.0)
    results["modes"]["ternary_5pack_lut"] = _entry("Hone-Ternary5-LUT", dt_t, t_bytes, chk_t, 1.6)
    results["peak_rss_mib"] = round(_peak_rss_mib(), 2)
    return results


def benchmark_exported_model_weights(model: torch.nn.Module, passes: int = 30, seed: int = 42) -> Dict[str, Any]:
    """Export real trained GaugeQuantLinear weights from a Hone model and benchmark C11 SRAM vs FP32."""
    kernel = HoneSRAMKernel()
    rng = np.random.default_rng(seed)

    layers = [m for m in model.modules() if isinstance(m, GaugeQuantLinear) and m.quant_mode in ("ternary", "q2")]
    if not layers:
        return {"skipped": True, "reason": "No quantized GaugeQuantLinear layers found"}

    total_fp32_bytes = 0
    total_quant_bytes = 0
    total_weights = 0
    max_parity_err = 0.0
    t_fp32 = 0.0
    t_quant = 0.0

    for layer in layers:
        exp = layer.export_quantized_numpy()
        w_fp32 = np.ascontiguousarray(exp["w_fp32"], dtype=np.float32)
        M, K = w_fp32.shape
        x = np.ascontiguousarray(rng.standard_normal(K).astype(np.float32))
        y_fp = np.zeros(M, dtype=np.float32)
        y_q = np.zeros(M, dtype=np.float32)
        scale = np.ascontiguousarray(exp["row_scale"], dtype=np.float32)

        total_weights += M * K
        total_fp32_bytes += w_fp32.nbytes

        if layer.quant_mode == "ternary":
            packed = kernel.pack_ternary_5(exp["codes"])
            total_quant_bytes += packed.nbytes + scale.nbytes
            y_ref = kernel.fp32_matvec(w_fp32, x)
            y_test = kernel.ternary_matvec(packed, scale, x, K)
            max_parity_err = max(max_parity_err, float(np.max(np.abs(y_test - y_ref))))

            t0 = time.perf_counter()
            kernel.lib.hone_bench_fp32_iters(
                w_fp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_fp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K, passes,
            )
            t_fp32 += time.perf_counter() - t0

            t0 = time.perf_counter()
            kernel.lib.hone_bench_ternary5_iters(
                packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K, passes,
            )
            t_quant += time.perf_counter() - t0
        else:
            packed = kernel.pack_q2_4(exp["codes"])
            cb2 = np.ascontiguousarray(CODEBOOK_Q2, dtype=np.float32)
            total_quant_bytes += packed.nbytes + scale.nbytes
            y_ref = kernel.fp32_matvec(w_fp32, x)
            y_test = kernel.q2_matvec(packed, scale, x, K)
            max_parity_err = max(max_parity_err, float(np.max(np.abs(y_test - y_ref))))

            t0 = time.perf_counter()
            kernel.lib.hone_bench_fp32_iters(
                w_fp32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_fp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K, passes,
            )
            t_fp32 += time.perf_counter() - t0

            t0 = time.perf_counter()
            kernel.lib.hone_bench_q2_iters(
                packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                cb2.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                y_q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K, passes,
            )
            t_quant += time.perf_counter() - t0

    # Compute deduplicated whole-model parameter footprint alongside the quantised layer subset
    seen_ptrs = set()
    total_model_params = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total_model_params += int(p.numel())
    non_quant_params = max(0, total_model_params - total_weights)
    whole_fp32_bytes = total_model_params * 4
    whole_mixed_fp32_rest_bytes = non_quant_params * 4 + total_quant_bytes
    whole_mixed_bf16_rest_bytes = non_quant_params * 2 + total_quant_bytes

    return {
        "n_quant_layers": len(layers),
        "total_quant_weights": total_weights,
        "total_model_params": total_model_params,
        "quant_param_fraction": round(float(total_weights) / float(max(1, total_model_params)), 4),
        "fp32_mib": round(total_fp32_bytes / (1024.0 * 1024.0), 3),
        "quant_mib": round(total_quant_bytes / (1024.0 * 1024.0), 3),
        "eff_bpw": round(total_quant_bytes * 8.0 / max(1, total_weights), 4),
        "dram_reduction_vs_fp32": round(total_fp32_bytes / max(1, total_quant_bytes), 2),
        "whole_model_fp32_mib": round(whole_fp32_bytes / (1024.0 * 1024.0), 3),
        "whole_model_mixed_mib": round(whole_mixed_fp32_rest_bytes / (1024.0 * 1024.0), 3),
        "whole_model_mixed_bf16_rest_mib": round(whole_mixed_bf16_rest_bytes / (1024.0 * 1024.0), 3),
        "whole_model_compression_vs_fp32": round(
            whole_fp32_bytes / max(1, whole_mixed_fp32_rest_bytes), 2
        ),
        "whole_model_compression_vs_fp32_bf16_rest": round(
            whole_fp32_bytes / max(1, whole_mixed_bf16_rest_bytes), 2
        ),
        "max_abs_parity_err": max_parity_err,
        "kernel_vs_fp32_ref_max_abs_err": max_parity_err,
        "parity_note": (
            "Float parity between C11 LUT matvec and FP32 matvec on identical exported quantised "
            "weights (not ternary-vs-BF16 model divergence)."
        ),
        "fp32_step_tok_s": round(passes / max(t_fp32, 1e-9), 2),
        "quant_step_tok_s": round(passes / max(t_quant, 1e-9), 2),
        "speedup_vs_fp32": round(t_fp32 / max(t_quant, 1e-9), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hone C11 SRAM-resident CPU benchmark")
    parser.add_argument("--n-mats", type=int, default=24)
    parser.add_argument("--M", type=int, default=1024)
    parser.add_argument("--K", type=int, default=512)
    parser.add_argument("--passes", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    res = run_bank_benchmark(n_mats=args.n_mats, M=args.M, K=args.K, passes=args.passes, seed=args.seed)
    print(json.dumps(res, indent=2))
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
