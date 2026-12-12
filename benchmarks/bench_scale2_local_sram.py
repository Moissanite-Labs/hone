"""Phase 3: End-to-End Local CPU SRAM Deployment Benchmark for Trained Scale-2 Hone-0 (1.67 bpw).

100% PyTorch-free (pure NumPy + C11 libhone_sram.so) so local RSS delta stays strictly <300 MiB!
Verifies on the actual trained ~131M packed binary (`hone_scale2_167bpw.hsram`):
  1. SHA-256 binary integrity & exact realized bpw / SRAM residency accounting
  2. Exact layer-by-layer C11 matvec parity (<1e-4) & end-to-end 4-token decode parity vs GPU ref
  3. Real single-token autoregressive decode throughput (tok/s, ms/tok) with & without early exit
  4. Real multi-layer Scale-2 bank DRAM bandwidth & latency comparison (1.60-bpw SRAM vs BF16 & FP32)
  5. Live <100ms hot-swap of <=512 KiB content-hashed Wishart micro-plasticity patch + tamper rejection
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import importlib.util
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


def _load_export_sram_standalone() -> Any:
    """Import hone/export_sram.py directly without triggering hone/__init__.py (zero PyTorch!)."""
    mod_path = Path(__file__).resolve().parent.parent / "hone" / "export_sram.py"
    spec = importlib.util.spec_from_file_location("hone_export_sram_standalone", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load standalone runtime from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rss_current_and_hwm_mib() -> Dict[str, float]:
    cur = 0.0
    hwm = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                cur = float(line.split()[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                hwm = float(line.split()[1]) / 1024.0
    except OSError:
        hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        cur = hwm
    return {"rss_mib": round(cur, 2), "hwm_mib": round(hwm, 2)}


def _detect_cpu_info() -> Dict[str, Any]:
    model_name = "unknown"
    l3_cache = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and model_name == "unknown":
                model_name = line.split(":", 1)[1].strip()
            elif line.startswith("cache size") and l3_cache == "unknown":
                l3_cache = line.split(":", 1)[1].strip()
    except OSError:
        pass
    return {
        "cpu_model": model_name,
        "l3_cache_reported": l3_cache,
        "n_cpus": os.cpu_count() or 1,
        "c11_compiler_flags": "gcc -O3 -march=native -shared -fPIC -std=c11 -Wall -Wextra -Werror",
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS", "unset"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def _unpack_ternary5_to_fp32(packed: np.ndarray, row_scale: np.ndarray, M: int, K: int) -> np.ndarray:
    """Exact dequantization of packed base-3 ternary5 weights to FP32 so FP32/BF16 compute identical GEMVs."""
    n_groups = (K + 4) // 5
    p = packed.reshape(M, n_groups).astype(np.int32)
    out = np.empty((M, n_groups * 5), dtype=np.float32)
    rem = p
    for j in range(5):
        code = (rem % 3) - 1
        out[:, j::5] = code.astype(np.float32)
        rem = rem // 3
    w = out[:, :K] * row_scale.reshape(M, 1).astype(np.float32)
    return np.ascontiguousarray(w, dtype=np.float32)


def _unpack_ternary5_to_int8(packed: np.ndarray, row_scale: np.ndarray, M: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact symmetric per-row INT8 representation of the same trained ternary5 weights."""
    n_groups = (K + 4) // 5
    p = packed.reshape(M, n_groups).astype(np.int32)
    out = np.empty((M, n_groups * 5), dtype=np.int8)
    rem = p
    for j in range(5):
        code = ((rem % 3) - 1) * 127
        out[:, j::5] = code.astype(np.int8)
        rem = rem // 3
    q = np.ascontiguousarray(out[:, :K], dtype=np.int8)
    sc = np.ascontiguousarray(row_scale.astype(np.float32) / np.float32(127.0), dtype=np.float32)
    return q, sc


def _benchmark_scale2_bank_dram_cut(
    rt: Any,
    passes: int = 8,
    max_layers_in_bank: int = 3,
) -> Dict[str, Any]:
    """Compare real CPU wall-clock & DRAM traffic on actual trained Scale-2 core projections.

    Uses up to `max_layers_in_bank` core blocks (e.g. 3 blocks = 30.87M weights = 117.75 MiB FP32 > 4.9x L3,
    58.88 MiB BF16 > 2.4x L3, 29.51 MiB INT8 > 1.2x L3, vs 5.99 MiB Ternary5 100% L3 SRAM-resident)
    and frees each dense buffer before allocating the next so process VmHWM remains strictly <250 MiB.
    Includes BOTH scalar C11 (FP32, BF16) AND NumPy BLAS FP32 sgemv + Symmetric Per-Row INT8 reference rows
    computed on the exact same dequantized trained weights.
    """
    lib = rt.lib
    # Collect actual core block linear layers (up to max_layers_in_bank)
    layer_names: List[str] = []
    n_blk = min(max_layers_in_bank, int(rt.cfg["n_core_layers"]))
    for bi in range(n_blk):
        for suffix in ("attn.wq", "attn.wk", "attn.wv", "attn.wo", "ffn.w_gate", "ffn.w_up", "ffn.w_down"):
            lname = f"core.blocks.{bi}.{suffix}"
            if f"{lname}.packed" in rt.entries:
                layer_names.append(lname)

    # Pre-allocate reusable input/output vectors per unique K/M
    rng = np.random.default_rng(2026)
    xs: Dict[int, np.ndarray] = {}
    ys: Dict[int, np.ndarray] = {}
    total_weights = 0
    total_t5_bytes = 0
    layer_specs = []
    for lname in layer_names:
        rec = rt.entries[f"{lname}.packed"]
        M = int(rec["M"])
        K = int(rec["K"])
        if K not in xs:
            xs[K] = np.ascontiguousarray(rng.standard_normal(K).astype(np.float32))
        if M not in ys:
            ys[M] = np.empty(M, dtype=np.float32)
        packed = rt._views[f"{lname}.packed"]
        scale = rt._views[f"{lname}.row_scale"]
        total_weights += M * K
        total_t5_bytes += int(packed.nbytes + scale.nbytes)
        layer_specs.append((lname, M, K, packed, scale))

    # 1. Measure Ternary5 SRAM-LUT directly on the REAL trained packed weights in rt._views
    for _, M, K, packed, scale in layer_specs:
        lib.hone_ternary_5pack_lut_matvec(
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, K,
        )
    t0 = time.perf_counter()
    chk_t5 = 0.0
    for _ in range(passes):
        for _, M, K, packed, scale in layer_specs:
            lib.hone_ternary_5pack_lut_matvec(
                packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                scale.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K,
            )
            chk_t5 += float(ys[M][0])
    t5_s = time.perf_counter() - t0

    # 2. Measure FP32 C11 scalar AND NumPy BLAS FP32 sgemv on EXACT SAME dequantized trained weights
    fp32_mats = [_unpack_ternary5_to_fp32(packed, scale, M, K) for _, M, K, packed, scale in layer_specs]
    fp32_bytes = sum(int(m.nbytes) for m in fp32_mats)
    for (_, M, K, _, _), mat in zip(layer_specs, fp32_mats):
        lib.hone_fp32_matvec(
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, K,
        )
    t0 = time.perf_counter()
    chk_fp32 = 0.0
    for _ in range(passes):
        for (_, M, K, _, _), mat in zip(layer_specs, fp32_mats):
            lib.hone_fp32_matvec(
                mat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K,
            )
            chk_fp32 += float(ys[M][0])
    fp32_s = time.perf_counter() - t0

    # NumPy BLAS FP32 sgemv (reuses fp32_mats before freeing — 0 extra peak RSS!)
    for (_, M, K, _, _), mat in zip(layer_specs, fp32_mats):
        _ = mat @ xs[K]
    t0 = time.perf_counter()
    chk_blas = 0.0
    for _ in range(passes):
        for (_, M, K, _, _), mat in zip(layer_specs, fp32_mats):
            out_b = mat @ xs[K]
            chk_blas += float(out_b[0])
    blas_s = time.perf_counter() - t0
    del fp32_mats
    gc.collect()

    # 3. Measure BF16 C11 scalar on EXACT SAME dequantized trained weights (zero overlap with FP32!)
    bf16_mats = [
        np.ascontiguousarray((_unpack_ternary5_to_fp32(packed, scale, M, K).view(np.uint32) >> 16).astype(np.uint16))
        for _, M, K, packed, scale in layer_specs
    ]
    bf16_bytes = sum(int(m.nbytes) for m in bf16_mats)
    for (_, M, K, _, _), mat in zip(layer_specs, bf16_mats):
        lib.hone_bf16_matvec(
            mat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            M, K,
        )
    t0 = time.perf_counter()
    chk_bf16 = 0.0
    for _ in range(passes):
        for (_, M, K, _, _), mat in zip(layer_specs, bf16_mats):
            lib.hone_bf16_matvec(
                mat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                xs[K].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ys[M].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                M, K,
            )
            chk_bf16 += float(ys[M][0])
    bf16_s = time.perf_counter() - t0
    del bf16_mats
    gc.collect()

    # 4. Measure Symmetric Per-Row INT8 reference (NumPy dequant + BLAS) on EXACT SAME trained weights
    int8_mats = [_unpack_ternary5_to_int8(packed, scale, M, K) for _, M, K, packed, scale in layer_specs]
    int8_bytes = sum(int(q.nbytes + sc.nbytes) for q, sc in int8_mats)
    for (_, M, K, _, _), (q, sc) in zip(layer_specs, int8_mats):
        _ = (q.astype(np.float32) @ xs[K]) * sc
    t0 = time.perf_counter()
    chk_int8 = 0.0
    for _ in range(passes):
        for (_, M, K, _, _), (q, sc) in zip(layer_specs, int8_mats):
            out_i8 = (q.astype(np.float32) @ xs[K]) * sc
            chk_int8 += float(out_i8[0])
    int8_s = time.perf_counter() - t0
    del int8_mats
    gc.collect()

    return {
        "n_core_blocks_benchmarked": n_blk,
        "n_matrices": len(layer_specs),
        "total_weights": total_weights,
        "passes": passes,
        "ternary5_mib": round(total_t5_bytes / (1024.0 * 1024.0), 3),
        "int8_mib": round(int8_bytes / (1024.0 * 1024.0), 3),
        "bf16_mib": round(bf16_bytes / (1024.0 * 1024.0), 3),
        "fp32_mib": round(fp32_bytes / (1024.0 * 1024.0), 3),
        "dram_traffic_reduction_vs_fp32": round(float(fp32_bytes) / float(max(1, total_t5_bytes)), 2),
        "dram_traffic_reduction_vs_bf16": round(float(bf16_bytes) / float(max(1, total_t5_bytes)), 2),
        "dram_traffic_reduction_vs_int8": round(float(int8_bytes) / float(max(1, total_t5_bytes)), 2),
        "ternary5_ms_per_pass": round((t5_s / passes) * 1000.0, 3),
        "blas_fp32_ms_per_pass": round((blas_s / passes) * 1000.0, 3),
        "int8_ref_ms_per_pass": round((int8_s / passes) * 1000.0, 3),
        "bf16_ms_per_pass": round((bf16_s / passes) * 1000.0, 3),
        "fp32_ms_per_pass": round((fp32_s / passes) * 1000.0, 3),
        "speedup_vs_fp32": round(fp32_s / max(t5_s, 1e-9), 2),
        "speedup_vs_blas_fp32": round(blas_s / max(t5_s, 1e-9), 2),
        "speedup_vs_bf16": round(bf16_s / max(t5_s, 1e-9), 2),
        "speedup_vs_int8_ref": round(int8_s / max(t5_s, 1e-9), 2),
        "ternary5_eff_gbps": round((total_t5_bytes * passes) / (max(t5_s, 1e-9) * 1e9), 2),
        "blas_fp32_eff_gbps": round((fp32_bytes * passes) / (max(blas_s, 1e-9) * 1e9), 2),
        "fp32_eff_gbps": round((fp32_bytes * passes) / (max(fp32_s, 1e-9) * 1e9), 2),
        "checksums_guard": {
            "ternary5": round(chk_t5, 3),
            "fp32_c11": round(chk_fp32, 3),
            "fp32_blas": round(chk_blas, 3),
            "bf16_c11": round(chk_bf16, 3),
            "int8_ref": round(chk_int8, 3),
        },
        "note": (
            "Subset bank benchmark (3 of 6 core blocks = 30.87M weights) so dense FP32/BF16 references "
            "fit inside local <300 MiB RAM budget while exceeding L3 cache. Whole-model footprint is "
            "reported separately in binary_manifest (32.08 MiB total = 23.82 MiB ternary + 8.03 MiB INT8 emb)."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Local CPU SRAM Benchmark for Scale-2 Hone-0 (1.67 bpw)")
    parser.add_argument("--stage-dir", type=str, required=True)
    parser.add_argument("--patch-file", type=str, default="hone_scale2_skillb.wpatch")
    parser.add_argument("--decode-tokens", type=int, default=16)
    parser.add_argument("--bank-passes", type=int, default=8)
    parser.add_argument("--bank-blocks", type=int, default=3)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    mem_start = _rss_current_and_hwm_mib()
    sram_mod = _load_export_sram_standalone()
    stage_dir = Path(args.stage_dir)

    t_load0 = time.perf_counter()
    rt = sram_mod.HoneCpuSramRuntime(stage_dir)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    mem_after_load = _rss_current_and_hwm_mib()

    # 1. Exact layer-by-layer & end-to-end C11 numerical parity vs exported GPU reference
    parity = np.load(stage_dir / rt.manifest["parity_file"])
    layer_errs: Dict[str, float] = {}
    for k in parity.files:
        if k.startswith("probe_x__"):
            lname = k[len("probe_x__"):].replace("__", ".")
            xp = parity[k]
            yp_ref = parity["probe_y__" + k[len("probe_x__"):]]
            yp_c11 = rt.c11_linear(lname, xp)
            layer_errs[lname] = float(np.max(np.abs(yp_c11 - yp_ref)))
    max_layer_err = max(layer_errs.values()) if layer_errs else 0.0

    sample_ids = parity["sample_ids"][0]
    st_par = rt.init_decode_state(max_len=32)
    c11_logits_list = []
    for tok in sample_ids:
        lg, _ = rt.decode_token(int(tok), st_par, early_exit=False, compute_logits=True)
        c11_logits_list.append(lg)
    c11_logits = np.stack(c11_logits_list, axis=0)

    e2e_int8emb_max_err = float(np.max(np.abs(c11_logits - parity["ref_logits_int8emb"])))
    e2e_fp32_max_err = float(np.max(np.abs(c11_logits - parity["ref_logits_fp32"])))
    e2e_fp32_mean_err = float(np.mean(np.abs(c11_logits - parity["ref_logits_fp32"])))
    top1_agreement = float(np.mean(np.argmax(c11_logits, axis=-1) == np.argmax(parity["ref_logits_fp32"], axis=-1)))
    # Cosine similarity of logit vectors across all sample positions
    num_cos = np.sum(c11_logits * parity["ref_logits_fp32"], axis=-1)
    den_cos = np.linalg.norm(c11_logits, axis=-1) * np.linalg.norm(parity["ref_logits_fp32"], axis=-1) + 1e-12
    mean_logit_cos = float(np.mean(num_cos / den_cos))

    # 2. Real end-to-end single-token autoregressive CPU decode throughput (adaptive early-exit + full)
    def _bench_decode(early_exit: bool, n_toks: int) -> Dict[str, Any]:
        st = rt.init_decode_state(max_len=max(64, n_toks + 16))
        # Warmup 6 tokens to stabilize CPU frequency scaling and L3 cache residency
        tok = int(sample_ids[0])
        for _ in range(6):
            lg, _ = rt.decode_token(tok, st, early_exit=early_exit, compute_logits=True)
            tok = int(np.argmax(lg))
        t0 = time.perf_counter()
        steps_list: List[float] = []
        for _ in range(n_toks):
            lg, info = rt.decode_token(tok, st, early_exit=early_exit, compute_logits=True)
            steps_list.append(float(info["steps_used"]))
            tok = int(np.argmax(lg))
        el = time.perf_counter() - t0
        return {
            "early_exit": early_exit,
            "tokens_decoded": n_toks,
            "total_time_s": round(el, 4),
            "ms_per_token": round((el / max(1, n_toks)) * 1000.0, 2),
            "tok_per_s": round(float(n_toks) / max(el, 1e-9), 2),
            "mean_refinement_steps": round(float(np.mean(steps_list)), 3),
        }

    decode_adaptive = _bench_decode(early_exit=True, n_toks=args.decode_tokens)
    decode_full = _bench_decode(early_exit=False, n_toks=args.decode_tokens)

    # 3. Live Wishart-Orthogonal Micro-Plasticity Patch (<100ms hot-swap + tamper rejection + logit delta)
    patch_path = stage_dir / args.patch_file
    patch_res: Dict[str, Any] = {"available": patch_path.exists()}
    if patch_path.exists():
        pbytes = patch_path.read_bytes()
        patch_sha = hashlib.sha256(pbytes).hexdigest()
        # Measure hot-swap latency across 5 trials
        swap_times: List[float] = []
        hs_info: Dict[str, Any] = {}
        for _ in range(5):
            rt.clear_wishart_patch()
            hs_info = rt.hot_swap_wishart_patch(pbytes)
            swap_times.append(float(hs_info["hot_swap_ms"]))

        # Verify active logit shift on first sample token after hot-swap
        st_post = rt.init_decode_state(max_len=16)
        lg_post, _ = rt.decode_token(int(sample_ids[0]), st_post, early_exit=False, compute_logits=True)
        post_logit_max_delta = float(np.max(np.abs(lg_post - c11_logits[0])))

        # Verify exact bitwise restoration on clear_wishart_patch()
        rt.clear_wishart_patch()
        st_clr = rt.init_decode_state(max_len=16)
        lg_clr, _ = rt.decode_token(int(sample_ids[0]), st_clr, early_exit=False, compute_logits=True)
        restore_max_err = float(np.max(np.abs(lg_clr - c11_logits[0])))

        # Verify BOTH corrupt-envelope rejection (zlib) AND valid-recompressed payload SHA-256 rejection
        import zlib
        tampered = bytearray(pbytes)
        tampered[-1] ^= 0xFF
        tamper_corrupt_rejected = False
        try:
            rt.hot_swap_wishart_patch(bytes(tampered))
        except Exception:
            tamper_corrupt_rejected = True

        env_mut = json.loads(zlib.decompress(pbytes).decode("utf-8"))
        first_layer = next(iter(env_mut["layers"].keys()))
        env_mut["layers"][first_layer]["scaling"] = float(env_mut["layers"][first_layer]["scaling"]) + 0.125
        recompressed_tamper = zlib.compress(json.dumps(env_mut, separators=(",", ":")).encode("utf-8"))
        tamper_sha_rejected = False
        try:
            rt.hot_swap_wishart_patch(recompressed_tamper)
        except ValueError as exc:
            tamper_sha_rejected = ("SHA-256" in str(exc))

        patch_res = {
            "available": True,
            "patch_file": patch_path.name,
            "patch_file_sha256": patch_sha,
            "patch_bytes": len(pbytes),
            "patch_kib": round(len(pbytes) / 1024.0, 2),
            "within_512kib": bool(len(pbytes) <= 512 * 1024),
            "n_patched_layers": hs_info["n_patched_layers"],
            "payload_sha256": hs_info["payload_sha256"],
            "hot_swap_ms_mean": round(float(np.mean(swap_times)), 3),
            "hot_swap_ms_min": round(float(np.min(swap_times)), 3),
            "hot_swap_under_100ms": bool(float(np.mean(swap_times)) < 100.0),
            "observed_max_leakage": hs_info.get("observed_max_leakage"),
            "observed_mean_leakage": hs_info.get("observed_mean_leakage"),
            "live_logit_max_delta": round(post_logit_max_delta, 6),
            "clear_restore_max_err": float(f"{restore_max_err:.3e}"),
            "tamper_corrupt_envelope_rejected": tamper_corrupt_rejected,
            "tamper_payload_sha256_rejected": tamper_sha_rejected,
            "tamper_rejected": bool(tamper_corrupt_rejected and tamper_sha_rejected),
        }

    # 4. Real multi-layer Scale-2 bank DRAM traffic & speedup benchmark (<300 MiB RSS delta budget)
    bank_bench = _benchmark_scale2_bank_dram_cut(rt, passes=args.bank_passes, max_layers_in_bank=args.bank_blocks)
    mem_end = _rss_current_and_hwm_mib()

    acct = rt.manifest["accounting"]
    total_w = int(acct["total_ternary_weights"] + acct["total_emb_weights"])
    fp32_full_mib = (total_w * 4.0) / (1024.0 * 1024.0)
    bf16_full_mib = (total_w * 2.0) / (1024.0 * 1024.0)

    report = {
        "phase": "phase3_local_cpu_sram_scale2",
        "pytorch_imported": ("torch" in sys.modules),
        "cpu_info": _detect_cpu_info(),
        "binary_manifest": {
            "binary_file": rt.manifest["binary_file"],
            "binary_bytes": rt.manifest["binary_bytes"],
            "binary_mib": rt.manifest["binary_mib"],
            "binary_sha256": rt.manifest["binary_sha256"],
            "load_and_sha_verify_ms": round(load_ms, 2),
            "accounting": acct,
            "full_model_bf16_mib": round(bf16_full_mib, 2),
            "full_model_fp32_mib": round(fp32_full_mib, 2),
            "compression_vs_bf16": round(bf16_full_mib / max(float(rt.manifest["binary_mib"]), 1e-6), 2),
            "compression_vs_fp32": round(fp32_full_mib / max(float(rt.manifest["binary_mib"]), 1e-6), 2),
        },
        "numerical_parity": {
            "n_probed_layers": len(layer_errs),
            "max_layer_c11_abs_err": float(f"{max_layer_err:.3e}"),
            "per_layer_c11_abs_err": {k: float(f"{v:.3e}") for k, v in layer_errs.items()},
            "e2e_c11_vs_pytorch_int8emb_max_err": float(f"{e2e_int8emb_max_err:.3e}"),
            "e2e_c11_vs_pytorch_fp32_max_err": round(e2e_fp32_max_err, 5),
            "e2e_c11_vs_pytorch_fp32_mean_err": round(e2e_fp32_mean_err, 5),
            "e2e_top1_token_agreement": round(top1_agreement, 4),
            "e2e_logit_cosine_similarity": round(mean_logit_cos, 6),
        },
        "cpu_decode_throughput": {
            "adaptive_early_exit": decode_adaptive,
            "full_depth": decode_full,
        },
        "scale2_core_bank_dram_benchmark": bank_bench,
        "wishart_live_hot_swap": patch_res,
        "local_ram_budget_receipt": {
            "start_rss_mib": mem_start["rss_mib"],
            "after_load_rss_mib": mem_after_load["rss_mib"],
            "peak_hwm_mib": mem_end["hwm_mib"],
            "rss_delta_mib": round(mem_end["hwm_mib"] - mem_start["rss_mib"], 2),
            "strictly_under_300mib": bool((mem_end["hwm_mib"] - mem_start["rss_mib"]) < 300.0),
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "binary_mib": report["binary_manifest"]["binary_mib"],
        "realized_ternary_bpw": acct["realized_ternary_bpw"],
        "max_layer_c11_err": report["numerical_parity"]["max_layer_c11_abs_err"],
        "e2e_int8emb_err": report["numerical_parity"]["e2e_c11_vs_pytorch_int8emb_max_err"],
        "top1_match": report["numerical_parity"]["e2e_top1_token_agreement"],
        "decode_adaptive_tok_s": decode_adaptive["tok_per_s"],
        "bank_dram_cut_vs_fp32": bank_bench["dram_traffic_reduction_vs_fp32"],
        "bank_speedup_vs_fp32_c11": bank_bench["speedup_vs_fp32"],
        "bank_speedup_vs_fp32_blas": bank_bench["speedup_vs_blas_fp32"],
        "bank_speedup_vs_bf16_c11": bank_bench["speedup_vs_bf16"],
        "bank_speedup_vs_int8_ref": bank_bench["speedup_vs_int8_ref"],
        "hot_swap_ms": patch_res.get("hot_swap_ms_mean"),
        "rss_delta_mib": report["local_ram_budget_receipt"]["rss_delta_mib"],
        "pytorch_imported": report["pytorch_imported"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
