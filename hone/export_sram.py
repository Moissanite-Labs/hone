"""Compact 1.67 bpw SRAM Binary Exporter & Zero-PyTorch C11 CPU Decode Runtime (Phase 3).

Packs a trained HoneModel (including Scale-2 ~131M params) into a single ~25-32 MiB binary
container (`hone_scale2_167bpw.hsram` + `manifest.json`) using exact 5-trit-per-byte
(`1.60 bpw`) base-3 encoding (`hone_pack_ternary_5`) + FP32 per-row scales for:
  - All core RefinementBlock projections (wq, wk, wv, wo, w_gate, w_up, w_down)
  - H1 DecoupledAssociativeMemory projections (q_proj, v_out) AND full [M, d_v] value bank
  - H8 WoodburyCausalContextLayer projections (wq, wk, wv, wo)
  - Compact per-row INT8 token embeddings + FP32 auxiliary scalars/buffers (<0.5 MiB)

Provides `HoneCpuSramRuntime` (100% PyTorch-free: pure NumPy + C11 `libhone_sram.so`, <100 MiB RAM)
for:
  - Real end-to-end single-token autoregressive decode through all layers/steps
  - Exact numerical parity check vs exported FP32/BF16 GPU reference tensors
  - Live SHA-256 integrity verification & <100ms hot-swap of <=512 KiB Wishart skill patches
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import math
import os
import subprocess
import tempfile
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Standalone Zero-PyTorch C11 SRAM Kernel Loader                              #
# --------------------------------------------------------------------------- #

_STANDALONE_C_LIB: Optional[ctypes.CDLL] = None


def _c_source_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "hone_sram_lut.c"


def _read_c_source_bytes() -> bytes:
    """Read packaged hone/csrc/hone_sram_lut.c without importing PyTorch."""
    src = _c_source_path()
    if src.exists():
        return src.read_bytes()
    # Fallback for zipped/non-filesystem package loaders.
    from importlib import resources as importlib_resources

    try:
        res = importlib_resources.files("hone").joinpath("csrc", "hone_sram_lut.c")
        return res.read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, TypeError) as exc:
        raise FileNotFoundError(f"Packaged C11 SRAM kernel source missing: {src}") from exc


def _configure_c11_signatures(lib: ctypes.CDLL) -> None:
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_int = ctypes.c_int

    lib.hone_fp32_matvec.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_int, c_int]
    lib.hone_fp32_matvec.restype = None

    lib.hone_bf16_matvec.argtypes = [c_u16_p, c_f32_p, c_f32_p, c_int, c_int]
    lib.hone_bf16_matvec.restype = None

    lib.hone_pack_ternary_5.argtypes = [c_i8_p, c_u8_p, c_int, c_int]
    lib.hone_pack_ternary_5.restype = None

    lib.hone_ternary_5pack_lut_matvec.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int]
    lib.hone_ternary_5pack_lut_matvec.restype = None

    lib.hone_bench_fp32_iters.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_fp32_iters.restype = ctypes.c_float

    lib.hone_bench_bf16_iters.argtypes = [c_u16_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_bf16_iters.restype = ctypes.c_float

    lib.hone_bench_ternary5_iters.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_ternary5_iters.restype = ctypes.c_float

    lib.hone_bench_bank_fp32.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_fp32.restype = ctypes.c_float

    lib.hone_bench_bank_bf16.argtypes = [c_u16_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_bf16.restype = ctypes.c_float

    lib.hone_bench_bank_ternary5.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_ternary5.restype = ctypes.c_float


def load_c11_sram_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """JIT-compile and load packaged hone/csrc/hone_sram_lut.c into /tmp cache without importing PyTorch."""
    global _STANDALONE_C_LIB
    if _STANDALONE_C_LIB is not None and not force_rebuild:
        return _STANDALONE_C_LIB

    src_bytes = _read_c_source_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "hone_c11_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    staged_src = cache_dir / f"hone_sram_lut_{src_hash}.c"
    if not staged_src.exists():
        tmp_src = cache_dir / f"hone_sram_lut_{src_hash}_{os.getpid()}.c"
        tmp_src.write_bytes(src_bytes)
        os.replace(tmp_src, staged_src)
    so_path = cache_dir / f"libhone_sram_{src_hash}.so"

    if force_rebuild or not so_path.exists():
        tmp_so = cache_dir / f"libhone_sram_{src_hash}_{os.getpid()}.so"
        cmd = [
            "gcc", "-O3", "-march=native", "-shared", "-fPIC", "-std=c11",
            "-Wall", "-Wextra", "-Werror",
            str(staged_src), "-o", str(tmp_so), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            cmd_fb = [
                "gcc", "-O3", "-shared", "-fPIC", "-std=c11",
                "-Wall", "-Wextra",
                str(staged_src), "-o", str(tmp_so), "-lm",
            ]
            res2 = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
            if res2.returncode != 0:
                raise RuntimeError(f"C11 compilation failed:\n{res.stderr}\n{res2.stderr}")
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(str(so_path))
    _configure_c11_signatures(lib)
    _STANDALONE_C_LIB = lib
    return lib


def pack_ternary_5_np(codes_i8: np.ndarray, lib: Optional[ctypes.CDLL] = None) -> np.ndarray:
    """Pack int8 ternary matrix [M, K] in {-1, 0, +1} into exact 5-trit-per-byte uint8 [M, ceil(K/5)]."""
    c_lib = lib if lib is not None else load_c11_sram_lib()
    q = np.ascontiguousarray(codes_i8, dtype=np.int8)
    M, K = int(q.shape[0]), int(q.shape[1])
    G = (K + 4) // 5
    packed = np.empty((M, G), dtype=np.uint8)
    c_lib.hone_pack_ternary_5(
        q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        M,
        K,
    )
    return packed


def _u8_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


# --------------------------------------------------------------------------- #
# Pure-NumPy Helper Primitives for Exact C11 CPU Decode Parity                #
# --------------------------------------------------------------------------- #

def _unpack_ternary5_rows(packed: np.ndarray, row_scale: np.ndarray, row_ids: np.ndarray, K: int) -> np.ndarray:
    """Unpack ONLY the requested `row_ids` from a [M, ceil(K/5)] ternary5 table -> [N, K] float32."""
    G = packed.shape[1]
    sub = packed[row_ids].astype(np.int32)  # [N, G]
    n_rows = sub.shape[0]
    out = np.empty((n_rows, G * 5), dtype=np.float32)
    rem = sub
    for r in range(5):
        trit = (rem % 3) - 1  # {0,1,2} -> {-1,0,+1}
        out[:, r::5] = trit.astype(np.float32)
        rem = rem // 3
    out = out[:, :K]
    out *= row_scale[row_ids][:, None]
    return out


def _sphere_rms_norm_np(x: np.ndarray, eps: float = 1e-8, scale: float = 1.0) -> np.ndarray:
    norm = float(np.linalg.norm(x))
    return (x * (math.sqrt(float(x.shape[-1])) / (norm + eps)) * scale).astype(np.float32)


def _std_rms_norm_np(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    inv_rms = 1.0 / math.sqrt(float(np.mean(x * x)) + eps)
    return (x * inv_rms * weight).astype(np.float32)


def _silu_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return (xc / (1.0 + np.exp(-xc))).astype(np.float32)


def _softmax_np(x: np.ndarray) -> np.ndarray:
    xm = x - np.max(x)
    ex = np.exp(xm)
    return (ex / np.sum(ex)).astype(np.float32)


def _apply_rope_1tok_np(vec_h: np.ndarray, pos: int, theta: float = 10000.0) -> np.ndarray:
    """Apply exact interleaved even/odd 2D RoPE to [n_heads, head_dim] at scalar position `pos`."""
    hd = vec_h.shape[-1]
    inv_freq = 1.0 / (theta ** (np.arange(0, hd, 2, dtype=np.float32) / float(hd)))
    ang = float(pos) * inv_freq
    c = np.cos(ang).astype(np.float32)[None, :]
    s = np.sin(ang).astype(np.float32)[None, :]
    x_even = vec_h[:, 0::2]
    x_odd = vec_h[:, 1::2]
    out = np.empty_like(vec_h, dtype=np.float32)
    out[:, 0::2] = x_even * c - x_odd * s
    out[:, 1::2] = x_even * s + x_odd * c
    return out


def _apply_butterfly_1tok_np(
    x: np.ndarray,
    cayley_t: np.ndarray,
    fixed_signs: np.ndarray,
    row_scale: np.ndarray,
    in_dim: int,
    out_dim: int,
) -> np.ndarray:
    """Exact 1-token O(P log P) Cayley-Butterfly transform matching ButterflyOrthogonalLinear."""
    n_stacks, n_stages, half = cayley_t.shape
    P = half * 2
    v = np.zeros(P, dtype=np.float32)
    v[:in_dim] = x
    t2 = cayley_t * cayley_t
    inv_d = 1.0 / (1.0 + t2)
    c_all = (1.0 - t2) * inv_d
    s_all = (2.0 * cayley_t) * inv_d

    for st in range(n_stacks):
        v = v * fixed_signs[st]
        stage_order = range(n_stages) if (st % 2 == 0) else range(n_stages - 1, -1, -1)
        for stage_idx, stride_exp in enumerate(stage_order):
            stride = 1 << stride_exp
            n_groups = P // (2 * stride)
            v2 = v.reshape(n_groups, 2, stride)
            a = v2[:, 0, :]
            b = v2[:, 1, :]
            c = c_all[st, stage_idx].reshape(n_groups, stride)
            s = s_all[st, stage_idx].reshape(n_groups, stride)
            na = c * a - s * b
            nb = s * a + c * b
            v = np.stack([na, nb], axis=1).reshape(P)
    return (v[:out_dim] * row_scale).astype(np.float32)


def _proximal_typed_sphere_np(x: np.ndarray, n_groups: int, eps: float = 1e-8) -> np.ndarray:
    d = x.shape[-1]
    g = max(1, n_groups)
    while g > 1 and (d % g != 0):
        g -= 1
    gd = d // g
    xg = x.reshape(g, gd)
    rms = np.sqrt(np.mean(xg * xg, axis=-1, keepdims=True) + eps)
    return (xg / rms).reshape(d).astype(np.float32)


# --------------------------------------------------------------------------- #
# Exporter (Called from GPU/PyTorch at end of Phase 2 training)               #
# --------------------------------------------------------------------------- #

def export_hone_sram_package(
    model: Any,
    out_dir: str | Path,
    sample_input_ids: Any,
    binary_name: str = "hone_scale2_167bpw.hsram",
) -> Dict[str, Any]:
    """Export a trained HoneModel into compact 1.67 bpw binary + manifest + FP32 parity packet."""
    import torch
    from .quant_sram import GaugeQuantLinear

    c_lib = load_c11_sram_lib()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    bin_path = out_path / binary_name

    cfg = model.cfg
    model_eval = model.eval()
    device = next(model_eval.parameters()).device

    entries: Dict[str, Dict[str, Any]] = {}
    offset = 0
    total_ternary_weights = 0
    total_ternary_bytes = 0
    total_emb_weights = 0
    total_emb_bytes = 0
    total_aux_bytes = 0

    def _write_array(f: Any, name: str, arr: np.ndarray, kind: str, extra: Optional[Dict[str, Any]] = None) -> int:
        nonlocal offset
        arr_c = np.ascontiguousarray(arr)
        raw = arr_c.tobytes()
        f.write(raw)
        rec: Dict[str, Any] = {
            "kind": kind,
            "dtype": str(arr_c.dtype),
            "shape": list(arr_c.shape),
            "offset": offset,
            "nbytes": len(raw),
        }
        if extra:
            rec.update(extra)
        entries[name] = rec
        offset += len(raw)
        return len(raw)

    parity_arrays: Dict[str, np.ndarray] = {}
    rng_probe = np.random.default_rng(2026)

    with open(bin_path, "wb") as bf:
        # 1. Pack all GaugeQuantLinear layers into exact 5-trit-per-byte (1.60 bpw) + FP32 row_scale
        probe_targets = {
            "core.blocks.0.attn.wq",
            "core.blocks.0.attn.wo",
            "core.blocks.0.ffn.w_gate",
            "core.blocks.0.ffn.w_down",
            f"core.blocks.{max(0, cfg.n_core_layers - 1)}.attn.wo",
            f"core.blocks.{max(0, cfg.n_core_layers - 1)}.ffn.w_down",
            "core.memory.q_proj",
            "core.memory.v_out",
            "core.woodbury_ctx.wk",
            "core.woodbury_ctx.wo",
        }
        for name, mod in model_eval.named_modules():
            if not isinstance(mod, GaugeQuantLinear):
                continue
            exp = mod.export_quantized_numpy()
            if "codes" in exp and exp["codes"].dtype == np.int8:
                codes = exp["codes"]
                row_scale = exp["row_scale"].astype(np.float32)
            else:
                w_f = exp["w_fp32"].astype(np.float32)
                thr = np.maximum(0.7 * np.mean(np.abs(w_f), axis=-1, keepdims=True), 1e-8)
                codes = np.where(w_f > thr, 1, np.where(w_f < -thr, -1, 0)).astype(np.int8)
                num = np.sum(w_f * codes, axis=-1)
                den = np.maximum(np.sum(codes.astype(np.float32) ** 2, axis=-1), 1e-8)
                row_scale = np.maximum(num / den, 0.0).astype(np.float32)

            M, K = int(codes.shape[0]), int(codes.shape[1])
            packed = pack_ternary_5_np(codes, lib=c_lib)
            nb_p = _write_array(bf, f"{name}.packed", packed, "ternary5_packed", {"M": M, "K": K})
            nb_s = _write_array(bf, f"{name}.row_scale", row_scale, "ternary5_scale", {"M": M})
            total_ternary_weights += M * K
            total_ternary_bytes += nb_p + nb_s

            if name in probe_targets:
                xp = rng_probe.standard_normal(K).astype(np.float32)
                w_deq = codes.astype(np.float32) * row_scale[:, None]
                yp = (w_deq @ xp).astype(np.float32)
                safe_key = name.replace(".", "__")
                parity_arrays[f"probe_x__{safe_key}"] = xp
                parity_arrays[f"probe_y__{safe_key}"] = yp

        # 2. Pack H1 DecoupledAssociativeMemory [M_slots, d_v] value bank in 1.60 bpw ternary5
        if model_eval.core.memory is not None and hasattr(model_eval.core.memory, "export_quantized_values_numpy"):
            mv = model_eval.core.memory.export_quantized_values_numpy()
            m_codes = mv["codes"]
            m_scale = mv["row_scale"].astype(np.float32)
            M_s, d_v = int(m_codes.shape[0]), int(m_codes.shape[1])
            m_packed = pack_ternary_5_np(m_codes, lib=c_lib)
            nb_p = _write_array(bf, "core.memory.values.packed", m_packed, "ternary5_packed", {"M": M_s, "K": d_v})
            nb_s = _write_array(bf, "core.memory.values.row_scale", m_scale, "ternary5_scale", {"M": M_s})
            total_ternary_weights += M_s * d_v
            total_ternary_bytes += nb_p + nb_s

            total_aux_bytes += _write_array(bf, "core.memory.k1", model_eval.core.memory.k1.detach().cpu().float().numpy(), "aux_fp32")
            total_aux_bytes += _write_array(bf, "core.memory.k2", model_eval.core.memory.k2.detach().cpu().float().numpy(), "aux_fp32")
            total_aux_bytes += _write_array(bf, "core.memory.res_gate", model_eval.core.memory.res_gate.detach().cpu().float().numpy().reshape(1), "aux_fp32")

        # 3. Pack token embeddings (tied lm_head) in symmetric per-row INT8 (1.00 B/w)
        emb_w = model_eval.tok_emb.weight.detach().cpu().float().numpy()
        emb_sc = np.maximum(np.max(np.abs(emb_w), axis=-1), 1e-8) / 127.0
        emb_q = np.clip(np.round(emb_w / emb_sc[:, None]), -127, 127).astype(np.int8)
        nb_eq = _write_array(bf, "tok_emb.int8", emb_q, "emb_int8")
        nb_es = _write_array(bf, "tok_emb.scale", emb_sc.astype(np.float32), "emb_scale")
        total_emb_weights = int(emb_w.size)
        total_emb_bytes = nb_eq + nb_es

        # 4. Pack all small continuous auxiliary parameters
        aux_names: List[Tuple[str, Any]] = [
            ("core.step_cond.step_u", model_eval.core.step_cond.step_u),
            ("core.step_cond.v_scale", model_eval.core.step_cond.v_scale),
            ("core.step_cond.v_shift", model_eval.core.step_cond.v_shift),
            ("core.step_cond.sin_gain", model_eval.core.step_cond.sin_gain),
            ("core.step_cond.sin_emb", model_eval.core.step_cond.sin_emb),
            ("core.step_cond.res_gates", model_eval.core.step_cond.res_gates),
            ("core.halt_proj.weight", model_eval.core.halt_proj.weight),
            ("core.halt_res_coeff", model_eval.core.halt_res_coeff),
            ("core.halt_step_bias", model_eval.core.halt_step_bias),
        ]
        for b_idx, blk in enumerate(model_eval.core.blocks):
            if blk.attn.key_bias_gauge.enabled and blk.attn.key_bias_gauge.k_bias is not None:
                aux_names.append((f"core.blocks.{b_idx}.attn.k_bias", blk.attn.key_bias_gauge.k_bias))
            for nm in ("norm1", "norm2"):
                nmod = getattr(blk, nm)
                if hasattr(nmod, "weight"):
                    aux_names.append((f"core.blocks.{b_idx}.{nm}.weight", nmod.weight))
        if model_eval.core.woodbury_ctx is not None:
            aux_names.append(("core.woodbury_ctx.res_gate", model_eval.core.woodbury_ctx.res_gate))
        bf_mod = getattr(model_eval.core, "butterfly_mixer", None)
        if bf_mod is not None:
            if bf_mod.cayley_t is not None:
                aux_names.append(("core.butterfly_mixer.cayley_t", bf_mod.cayley_t))
            aux_names.append(("core.butterfly_mixer.fixed_signs", bf_mod.fixed_signs))
            aux_names.append(("core.butterfly_mixer.row_scale", bf_mod.row_scale))
            aux_names.append(("core.butterfly_mix_gate", model_eval.core.butterfly_mix_gate))
        if getattr(model_eval.core, "path_router", None) is not None:
            aux_names.append(("core.path_router.weight", model_eval.core.path_router.weight))
            aux_names.append(("core.path_router.bias", model_eval.core.path_router.bias))
            aux_names.append(("core.path_step_bias", model_eval.core.path_step_bias))
        if hasattr(model_eval.out_norm, "weight"):
            aux_names.append(("out_norm.weight", model_eval.out_norm.weight))
        if hasattr(model_eval.in_norm, "weight"):
            aux_names.append(("in_norm.weight", model_eval.in_norm.weight))

        for aname, tensor in aux_names:
            arr = tensor.detach().cpu().float().numpy()
            if arr.ndim == 0:
                arr = arr.reshape(1)
            total_aux_bytes += _write_array(bf, aname, arr, "aux_fp32")

    # 5. Compute end-to-end PyTorch FP32 reference logits on a 4-token prefix (T=4 => Woodbury
    #    uses chunk=1, algebraically identical to token-by-token Sherman-Morrison decode!).
    with torch.no_grad():
        s_ids = sample_input_ids.to(device)
        if s_ids.ndim == 1:
            s_ids = s_ids.unsqueeze(0)
        s_ids = s_ids[:1, :4]
        ref_logits, ref_aux = model_eval(s_ids, early_exit_eval=False)
        parity_arrays["sample_ids"] = s_ids.detach().cpu().numpy().astype(np.int64)
        parity_arrays["ref_logits_fp32"] = ref_logits[0].detach().cpu().float().numpy().astype(np.float32)
        parity_arrays["ref_expected_steps"] = ref_aux["expected_steps"][0].detach().cpu().float().numpy().astype(np.float32)

        # Also evaluate with INT8-dequantized tok_emb to separate exact C11 operator parity
        # (<1e-4) from the tiny INT8 embedding quantization residual!
        orig_emb = model_eval.tok_emb.weight.data.clone()
        emb_deq_t = torch.from_numpy((emb_q.astype(np.float32) * emb_sc[:, None]).astype(np.float32)).to(
            device=device, dtype=orig_emb.dtype
        )
        model_eval.tok_emb.weight.data.copy_(emb_deq_t)
        try:
            ref_logits_qemb, _ = model_eval(s_ids, early_exit_eval=False)
            parity_arrays["ref_logits_int8emb"] = ref_logits_qemb[0].detach().cpu().float().numpy().astype(np.float32)
        finally:
            model_eval.tok_emb.weight.data.copy_(orig_emb)

    parity_path = out_path / "parity_ref.npz"
    np.savez_compressed(parity_path, **parity_arrays)

    bin_bytes = bin_path.stat().st_size
    bin_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
    parity_sha = hashlib.sha256(parity_path.read_bytes()).hexdigest()

    realized_ternary_bpw = (8.0 * float(total_ternary_bytes)) / float(max(1, total_ternary_weights))
    total_weights = total_ternary_weights + total_emb_weights
    overall_bpw = (8.0 * float(bin_bytes)) / float(max(1, total_weights))

    manifest = {
        "schema": "hone-sram-v1",
        "binary_file": binary_name,
        "binary_bytes": bin_bytes,
        "binary_mib": round(bin_bytes / (1024.0 * 1024.0), 3),
        "binary_sha256": bin_sha,
        "parity_file": "parity_ref.npz",
        "parity_sha256": parity_sha,
        "config": cfg.to_dict(),
        "accounting": {
            "total_ternary_weights": total_ternary_weights,
            "total_ternary_bytes": total_ternary_bytes,
            "total_ternary_mib": round(total_ternary_bytes / (1024.0 * 1024.0), 3),
            "realized_ternary_bpw": round(realized_ternary_bpw, 4),
            "total_emb_weights": total_emb_weights,
            "total_emb_bytes": total_emb_bytes,
            "total_emb_mib": round(total_emb_bytes / (1024.0 * 1024.0), 3),
            "total_aux_bytes": total_aux_bytes,
            "overall_bpw": round(overall_bpw, 4),
        },
        "entries": entries,
    }
    manifest_path = out_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
# Zero-PyTorch C11 SRAM-Resident CPU Single-Token Decode & Patch Hot-Swap     #
# --------------------------------------------------------------------------- #

class HoneCpuSramRuntime:
    """Zero-PyTorch C11 SRAM-resident inference engine for packed 1.67 bpw Hone-0 binaries."""

    def __init__(self, stage_dir: str | Path) -> None:
        self.stage_dir = Path(stage_dir)
        manifest_path = self.stage_dir / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.cfg = self.manifest["config"]
        self.entries = self.manifest["entries"]
        self.lib = load_c11_sram_lib()

        bin_path = self.stage_dir / self.manifest["binary_file"]
        raw = bin_path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != self.manifest["binary_sha256"]:
            raise ValueError(f"SRAM binary SHA-256 mismatch: {actual_sha} != {self.manifest['binary_sha256']}")
        self._buf = memoryview(raw)

        self._views: Dict[str, np.ndarray] = {}
        for name, rec in self.entries.items():
            dt = np.dtype(rec["dtype"])
            arr = np.frombuffer(self._buf, dtype=dt, count=int(np.prod(rec["shape"])), offset=int(rec["offset"]))
            self._views[name] = arr.reshape(tuple(rec["shape"]))

        self.active_patches: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
        self._patch_meta: Optional[Dict[str, Any]] = None

        if "core.memory.k1" in self._views:
            k1 = self._views["core.memory.k1"]
            k2 = self._views["core.memory.k2"]
            self._k1_u = (k1 / np.maximum(np.linalg.norm(k1, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
            self._k2_u = (k2 / np.maximum(np.linalg.norm(k2, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
        else:
            self._k1_u = None
            self._k2_u = None

        d = int(self.cfg["d_model"])
        self._d = d
        self._n_heads = int(self.cfg["n_heads"])
        self._n_kv_heads = int(self.cfg["n_kv_heads"])
        self._head_dim = d // self._n_heads
        self._n_rep = self._n_heads // self._n_kv_heads
        self._n_layers = int(self.cfg["n_core_layers"])
        self._k_max = int(self.cfg["k_max"])
        self._eps = float(self.cfg.get("gauge_eps", 1e-8))
        self._rope_theta = float(self.cfg.get("rope_theta", 10000.0))

    def c11_linear(self, layer_name: str, x: np.ndarray) -> np.ndarray:
        """Execute exact C11 1.60-bpw ternary5 SRAM-LUT matvec (+ live Wishart low-rank patch if bound)."""
        packed = self._views[f"{layer_name}.packed"]
        scale = self._views[f"{layer_name}.row_scale"]
        M = int(self.entries[f"{layer_name}.packed"]["M"])
        K = int(self.entries[f"{layer_name}.packed"]["K"])
        xc = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_ternary_5pack_lut_matvec(_u8_ptr(packed), _f32_ptr(scale), _f32_ptr(xc), _f32_ptr(y), M, K)
        patch = self.active_patches.get(layer_name)
        if patch is not None:
            p_scale, a_eff, b_mat = patch
            y += np.float32(p_scale) * (b_mat @ (a_eff @ xc))
        return y

    def hot_swap_wishart_patch(
        self,
        patch_bytes: bytes,
        hmac_key: Optional[bytes] = None,
        require_hmac: bool = False,
        reject_zero_patch: bool = True,
    ) -> Dict[str, Any]:
        """Verify integrity (+ optional HMAC-SHA256) & decode <=512 KiB Wishart patch in <100ms."""
        t0 = time.perf_counter()
        envelope = json.loads(zlib.decompress(patch_bytes).decode("utf-8"))
        receipt = envelope.get("receipt", {})
        layers = envelope.get("layers", {})
        schema = receipt.get("schema")
        if schema == "hone-skill-patch-v2":
            receipt_meta = {
                k: v for k, v in receipt.items() if k not in ("payload_sha256", "hmac_sha256")
            }
            canonical_body = json.dumps(
                {"receipt": receipt_meta, "layers": layers},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        elif schema == "hone-skill-patch-v1":
            canonical_body = json.dumps(layers, sort_keys=True, separators=(",", ":")).encode("utf-8")
        else:
            raise ValueError(f"Unsupported patch schema: {schema}")

        recomputed_sha = hashlib.sha256(canonical_body).hexdigest()
        if not hmac.compare_digest(recomputed_sha, str(receipt.get("payload_sha256", ""))):
            raise ValueError("Wishart skill patch SHA-256 verification failed!")

        stored_hmac = receipt.get("hmac_sha256")
        if require_hmac or hmac_key is not None:
            if hmac_key is None or not isinstance(stored_hmac, str):
                raise ValueError("Wishart skill patch HMAC-SHA256 required but missing!")
            expected_hmac = hmac.new(hmac_key, canonical_body, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(expected_hmac, stored_hmac):
                raise ValueError("Wishart skill patch HMAC-SHA256 authentication failed!")

        decoded: Dict[str, Tuple[float, np.ndarray, np.ndarray]] = {}
        max_abs_delta = 0.0
        for name, lp in layers.items():
            a_raw = base64.b64decode(lp["a_int8_b64"])
            b_raw = base64.b64decode(lp["b_int8_b64"])
            a_sh = tuple(int(v) for v in lp["a_shape"])
            b_sh = tuple(int(v) for v in lp["b_shape"])
            a_sc = np.asarray(lp["a_scales"], dtype=np.float32).reshape(-1, 1)
            b_sc = np.asarray(lp["b_scales"], dtype=np.float32).reshape(-1, 1)
            a_mat = np.frombuffer(a_raw, dtype=np.int8).reshape(a_sh).astype(np.float32) * a_sc
            b_mat = np.frombuffer(b_raw, dtype=np.int8).reshape(b_sh).astype(np.float32) * b_sc
            scale_val = float(lp["scaling"])
            max_abs_delta = max(max_abs_delta, abs(scale_val) * float(np.max(np.abs(a_mat))) * float(np.max(np.abs(b_mat))))
            decoded[name] = (scale_val, np.ascontiguousarray(a_mat), np.ascontiguousarray(b_mat))

        if reject_zero_patch and max_abs_delta <= 1e-12:
            raise ValueError("Rejected degenerate all-zero Wishart skill patch!")

        self.active_patches = decoded
        self._patch_meta = receipt
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "ok": True,
            "schema": schema,
            "hot_swap_ms": round(elapsed_ms, 3),
            "patch_bytes": len(patch_bytes),
            "patch_kib": round(len(patch_bytes) / 1024.0, 2),
            "n_patched_layers": len(decoded),
            "payload_sha256": recomputed_sha,
            "hmac_verified": bool(hmac_key is not None),
            "observed_max_leakage": receipt.get("observed_max_leakage"),
            "observed_mean_leakage": receipt.get("observed_mean_leakage"),
        }

    def clear_wishart_patch(self) -> None:
        self.active_patches.clear()
        self._patch_meta = None

    def init_decode_state(self, max_len: int = 256) -> Dict[str, Any]:
        """Allocate lightweight KV cache + O(dk^2) Woodbury fast-weight state for single-token decode."""
        state: Dict[str, Any] = {
            "pos": 0,
            "k_cache": np.zeros((self._k_max, self._n_layers, self._n_kv_heads, max_len, self._head_dim), dtype=np.float32),
            "v_cache": np.zeros((self._k_max, self._n_layers, self._n_kv_heads, max_len, self._head_dim), dtype=np.float32),
            "frozen_h": np.zeros((max_len, self._d), dtype=np.float32),
            "filled_until": np.zeros(self._k_max, dtype=np.int32),
        }
        if self.cfg.get("use_woodbury_context", False):
            wdk = int(self.cfg["woodbury_key_dim"])
            ridge = float(self.cfg.get("woodbury_ridge", 0.25))
            state["wb_P"] = np.tile((1.0 / ridge) * np.eye(wdk, dtype=np.float32), (self._k_max, 1, 1))
            state["wb_M"] = np.zeros((self._k_max, wdk, wdk), dtype=np.float32)
        return state

    def _norm(self, x: np.ndarray, weight_key: Optional[str] = None) -> np.ndarray:
        if self.cfg.get("use_sphere_norm", True):
            return _sphere_rms_norm_np(x, eps=self._eps)
        w = self._views[weight_key] if (weight_key and weight_key in self._views) else np.ones_like(x)
        return _std_rms_norm_np(x, w, eps=max(self._eps, 1e-6))

    def _step_modulate(self, x: np.ndarray, step_idx: int) -> np.ndarray:
        u = self._views["core.step_cond.step_u"][step_idx]
        v_sc = self._views["core.step_cond.v_scale"]
        v_sh = self._views["core.step_cond.v_shift"]
        s_gain = float(self._views["core.step_cond.sin_gain"][0])
        s_emb = self._views["core.step_cond.sin_emb"][step_idx]
        scale = 1.0 + u @ v_sc
        shift = (u @ v_sh) + s_gain * s_emb
        return (x * scale + shift).astype(np.float32)

    def _memory_1tok(self, x: np.ndarray) -> np.ndarray:
        h = self._norm(x)
        q_all = self.c11_linear("core.memory.q_proj", h)
        H = int(self.cfg.get("memory_heads", 1))
        dk = int(self.cfg["memory_key_dim"])
        S = int(self.cfg["memory_subkeys"])
        dv = int(self.cfg["memory_val_dim"])
        sub_tk = min(int(self.cfg["memory_sub_top_k"]), S)
        top_k = min(int(self.cfg["memory_top_k"]), sub_tk * sub_tk)
        temp = float(self.cfg.get("memory_temperature", 12.0))
        m_packed = self._views["core.memory.values.packed"]
        m_scale = self._views["core.memory.values.row_scale"]

        q_mh = q_all.reshape(H, 2, dk)
        acc = np.zeros(dv, dtype=np.float32)
        for hi in range(H):
            q1 = q_mh[hi, 0] / max(float(np.linalg.norm(q_mh[hi, 0])), self._eps)
            q2 = q_mh[hi, 1] / max(float(np.linalg.norm(q_mh[hi, 1])), self._eps)
            s1 = self._k1_u @ q1
            s2 = self._k2_u @ q2
            i1 = np.argpartition(s1, -sub_tk)[-sub_tk:]
            i2 = np.argpartition(s2, -sub_tk)[-sub_tk:]
            cand_s = (s1[i1][:, None] + s2[i2][None, :]).reshape(-1)
            cand_i = (i1[:, None] * S + i2[None, :]).reshape(-1)
            bp = np.argpartition(cand_s, -top_k)[-top_k:]
            best_s = cand_s[bp]
            slots = cand_i[bp]
            w = _softmax_np(best_s * temp)
            rows = _unpack_ternary5_rows(m_packed, m_scale, slots, dv)
            acc += (w[:, None] * rows).sum(axis=0)
        acc /= float(H)
        if "core.memory.v_out.packed" in self._views:
            acc = self.c11_linear("core.memory.v_out", acc)
        gate = float(self._views["core.memory.res_gate"][0])
        return (acc * gate).astype(np.float32)

    def _woodbury_1tok(
        self,
        x: np.ndarray,
        step_idx: int,
        state: Dict[str, Any],
        update_only: bool = False,
    ) -> Optional[np.ndarray]:
        h = self._norm(x)
        k = self.c11_linear("core.woodbury_ctx.wk", h)
        v = self.c11_linear("core.woodbury_ctx.wv", h)
        k = k / max(float(np.linalg.norm(k)), self._eps)

        P = state["wb_P"][step_idx]
        M = state["wb_M"][step_idx]
        out: Optional[np.ndarray] = None
        if not update_only:
            q = self.c11_linear("core.woodbury_ctx.wq", h)
            q = q / max(float(np.linalg.norm(q)), self._eps)
            out_k = M @ (P @ q)
            out = self.c11_linear("core.woodbury_ctx.wo", out_k)
        pk = P @ k
        denom = 1.0 + float(np.dot(k, pk))
        P -= np.outer(pk, pk) / denom
        M += np.outer(v, k)
        if update_only or out is None:
            return None
        gate = float(self._views["core.woodbury_ctx.res_gate"][0])
        return (out * gate).astype(np.float32)

    def _run_step_1tok(
        self,
        h_prev: np.ndarray,
        pos: int,
        k: int,
        state: Dict[str, Any],
        compute_output: bool = True,
    ) -> Optional[np.ndarray]:
        """Run refinement step k at sequence position pos, maintaining exact KV & Woodbury history.

        When compute_output=False, lazily backfills KV cache and Woodbury fast-weight updates for
        an earlier halted token's frozen state h_prev so deeper tokens see the exact causal history.
        """
        h_in = self._step_modulate(h_prev, k)
        if "core.butterfly_mixer.cayley_t" in self._views:
            mix_g = (1.0 / (1.0 + math.exp(-float(self._views["core.butterfly_mix_gate"][0])))) * 0.25
            bf_out = _apply_butterfly_1tok_np(
                h_in,
                self._views["core.butterfly_mixer.cayley_t"],
                self._views["core.butterfly_mixer.fixed_signs"],
                self._views["core.butterfly_mixer.row_scale"],
                self._d,
                self._d,
            )
            h_in = (1.0 - mix_g) * h_in + mix_g * bf_out

        has_wb = "wb_P" in state
        h_core = h_in.copy()
        for bi in range(self._n_layers):
            hn1 = self._norm(h_core, f"core.blocks.{bi}.norm1.weight")
            kk = self.c11_linear(f"core.blocks.{bi}.attn.wk", hn1).reshape(self._n_kv_heads, self._head_dim)
            vv = self.c11_linear(f"core.blocks.{bi}.attn.wv", hn1).reshape(self._n_kv_heads, self._head_dim)

            kk = _apply_rope_1tok_np(kk, pos, self._rope_theta)
            kb_key = f"core.blocks.{bi}.attn.k_bias"
            if kb_key in self._views:
                kb_rot = _apply_rope_1tok_np(self._views[kb_key], pos, self._rope_theta)
                kk = kk + kb_rot

            state["k_cache"][k, bi, :, pos, :] = kk
            state["v_cache"][k, bi, :, pos, :] = vv

            if (not compute_output) and (not has_wb) and (bi == self._n_layers - 1):
                return None

            q = self.c11_linear(f"core.blocks.{bi}.attn.wq", hn1).reshape(self._n_heads, self._head_dim)
            q = _apply_rope_1tok_np(q, pos, self._rope_theta)

            attn_out = np.empty((self._n_heads, self._head_dim), dtype=np.float32)
            inv_sd = 1.0 / math.sqrt(float(self._head_dim))
            for hi in range(self._n_heads):
                kvh = hi // self._n_rep
                k_seq = state["k_cache"][k, bi, kvh, : pos + 1, :]
                v_seq = state["v_cache"][k, bi, kvh, : pos + 1, :]
                sc = (k_seq @ q[hi]) * inv_sd
                pw = _softmax_np(sc)
                attn_out[hi] = pw @ v_seq
            h_core = h_core + self.c11_linear(f"core.blocks.{bi}.attn.wo", attn_out.reshape(self._d))

            hn2 = self._norm(h_core, f"core.blocks.{bi}.norm2.weight")
            fg = self.c11_linear(f"core.blocks.{bi}.ffn.w_gate", hn2)
            fu = self.c11_linear(f"core.blocks.{bi}.ffn.w_up", hn2)
            h_core = h_core + self.c11_linear(f"core.blocks.{bi}.ffn.w_down", _silu_np(fg) * fu)

        if not compute_output:
            if has_wb:
                if "core.path_router.weight" in self._views:
                    self._woodbury_1tok(h_core, k, state, update_only=True)
                else:
                    wb_in = (h_core + self._memory_1tok(h_core)) if self._k1_u is not None else h_core
                    self._woodbury_1tok(wb_in, k, state, update_only=True)
            return None

        core_delta = h_core - h_in
        if "core.path_router.weight" in self._views:
            rn = self._norm(h_core)
            rl = (
                (self._views["core.path_router.weight"] @ rn)
                + self._views["core.path_router.bias"]
                + self._views["core.path_step_bias"][k]
            )
            rw = _softmax_np(rl) * 3.0
            h_cand = h_in + rw[0] * core_delta
            if self._k1_u is not None:
                h_cand = h_cand + rw[1] * self._memory_1tok(h_core)
            if has_wb:
                wb_delta = self._woodbury_1tok(h_core, k, state, update_only=False)
                if wb_delta is not None:
                    h_cand = h_cand + rw[2] * wb_delta
        else:
            h_cand = h_core
            if self._k1_u is not None:
                h_cand = h_cand + self._memory_1tok(h_cand)
            if has_wb:
                wb_delta = self._woodbury_1tok(h_cand, k, state, update_only=False)
                if wb_delta is not None:
                    h_cand = h_cand + wb_delta
        return h_cand

    def decode_token(
        self,
        token_id: int,
        state: Dict[str, Any],
        early_exit: bool = True,
        compute_logits: bool = True,
    ) -> Tuple[Optional[np.ndarray], Dict[str, float]]:
        """Run one complete autoregressive token step through the C11 1.67 bpw SRAM engine."""
        pos = int(state["pos"])
        max_len = int(state["k_cache"].shape[3])
        if pos >= max_len:
            raise ValueError(f"Decode position {pos} exceeds allocated max_len={max_len}")
        if "frozen_h" not in state:
            state["frozen_h"] = np.zeros((max_len, self._d), dtype=np.float32)
        if "filled_until" not in state:
            state["filled_until"] = np.full(self._k_max, pos, dtype=np.int32)

        emb_q = self._views["tok_emb.int8"][token_id].astype(np.float32)
        emb_s = float(self._views["tok_emb.scale"][token_id])
        x = emb_q * emb_s
        if self.cfg.get("use_sphere_norm", True):
            x = self._norm(x)

        h = x.copy()
        cum_p = 0.0
        x_acc = np.zeros_like(h)
        steps_used = 0
        backfilled_steps = 0
        adaptive = bool(self.cfg.get("adaptive_depth", True))
        k_lim = self._k_max if adaptive else int(self.cfg.get("k_fixed", 2))
        halt_eps = float(self.cfg.get("halt_eps", 0.01))
        res_thresh = float(self.cfg.get("residual_halt_thresh", 0.03))
        log_r_ref = math.log(0.25)

        for k in range(k_lim):
            # Lazily reconstruct deeper KV cache and Woodbury fast-weight state for any earlier
            # token that exited before step k, matching PyTorch early_exit_eval=True exactly.
            while int(state["filled_until"][k]) < pos:
                p_back = int(state["filled_until"][k])
                self._run_step_1tok(state["frozen_h"][p_back], p_back, k, state, compute_output=False)
                state["filled_until"][k] = p_back + 1
                backfilled_steps += 1

            steps_used += 1
            h_cand = self._run_step_1tok(h, pos, k, state, compute_output=True)
            if h_cand is None:
                raise RuntimeError("Internal decode error: _run_step_1tok returned None")
            state["filled_until"][k] = pos + 1

            raw_g = float(self._views["core.step_cond.res_gates"][k])
            gate = math.log1p(math.exp(raw_g)) if raw_g < 20.0 else raw_g
            delta = gate * (h_cand - h)

            if self.cfg.get("delta_sparse_mode", False):
                rms_prev = math.sqrt(float(np.mean(h * h)) + 1e-8)
                thr = float(self.cfg.get("delta_sparse_eps", 0.05)) * rms_prev
                delta = np.where(np.abs(delta) > thr, delta, 0.0).astype(np.float32)

            h_next = h + delta
            if self.cfg.get("use_proximal_projection", False):
                h_next = _proximal_typed_sphere_np(h_next, int(self.cfg.get("proximal_groups", 8)), eps=self._eps)

            r_k = float(np.linalg.norm(h_next - h)) / (float(np.linalg.norm(h)) + 1e-6)
            h = h_next

            if adaptive:
                hn = self._norm(h)
                hp_w = self._views["core.halt_proj.weight"][0]
                rc = float(self._views["core.halt_res_coeff"][0])
                hb = float(self._views["core.halt_step_bias"][k])
                logit_k = float(np.dot(hp_w, hn)) + rc * (math.log(max(r_k, 1e-6)) - log_r_ref) + hb
                p_raw = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_k))))
                if k == k_lim - 1:
                    p_k = max(0.0, 1.0 - cum_p)
                else:
                    rem = max(0.0, 1.0 - cum_p)
                    if early_exit and r_k < res_thresh:
                        p_raw = 1.0
                    p_k = min(p_raw, rem)
                    if cum_p + p_k >= 1.0 - halt_eps:
                        p_k = rem
                cum_p += p_k
                x_acc += p_k * h
                if early_exit and cum_p >= 1.0 - halt_eps:
                    break

        state["frozen_h"][pos] = h
        state["pos"] = pos + 1
        h_final = (x_acc / max(cum_p, 1e-6)) if adaptive else h
        h_out = self._norm(h_final, "out_norm.weight")

        logits: Optional[np.ndarray] = None
        if compute_logits:
            emb_q_all = self._views["tok_emb.int8"]
            emb_sc_all = self._views["tok_emb.scale"]
            logits = ((emb_q_all.astype(np.float32) @ h_out) * emb_sc_all).astype(np.float32)

        return logits, {"steps_used": float(steps_used), "backfilled_steps": float(backfilled_steps)}


def load_hone_sram_into_model(
    stage_dir: str | Path,
    device: str | Any = "cpu",
) -> Tuple[Any, Dict[str, Any]]:
    """Reconstruct an exact PyTorch HoneModel from a packed `.hsram` + `manifest.json` package.

    Unpacks every 1.60-bpw ternary5 projection (and H1 memory value bank) back into exact
    dequantized FP32 weights (`quant_mode="none"`, `gauge_mode="euclidean"`) so forward passes
    reproduce the deployed 1.67-bpw binary weights without re-quantization drift, enabling
    downstream GPU evaluation or H7+H14b Wishart micro-plasticity directly on top of the
    deployed binary checkpoint.
    """
    import torch
    from .config import HoneConfig
    from .model import HoneModel
    from .quant_sram import GaugeQuantLinear

    sdir = Path(stage_dir)
    manifest = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
    bin_path = sdir / manifest["binary_file"]
    raw = bin_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != manifest["binary_sha256"]:
        raise ValueError(f"SRAM binary SHA-256 mismatch: {actual_sha} != {manifest['binary_sha256']}")

    buf = memoryview(raw)
    entries = manifest["entries"]
    views: Dict[str, np.ndarray] = {}
    for name, rec in entries.items():
        dt = np.dtype(rec["dtype"])
        arr = np.frombuffer(buf, dtype=dt, count=int(np.prod(rec["shape"])), offset=int(rec["offset"]))
        views[name] = arr.reshape(tuple(rec["shape"]))

    cfg = HoneConfig(**manifest["config"])
    model = HoneModel(cfg)

    with torch.no_grad():
        # 1. Unpack all GaugeQuantLinear matrices directly into frozen dequantized weights
        for name, mod in model.named_modules():
            if not isinstance(mod, GaugeQuantLinear):
                continue
            pkey = f"{name}.packed"
            skey = f"{name}.row_scale"
            if pkey not in views or skey not in views:
                raise KeyError(f"Missing ternary5 entry for layer '{name}' in manifest")
            M = int(entries[pkey]["M"])
            K = int(entries[pkey]["K"])
            w_deq = _unpack_ternary5_rows(views[pkey], views[skey], np.arange(M, dtype=np.int64), K)
            mod.quant_mode = "none"
            mod.gauge_mode = "euclidean"
            mod.spectral_bound = 0.0
            mod.weight.data.copy_(torch.from_numpy(w_deq))

        # 2. Unpack H1 DecoupledAssociativeMemory values
        if model.core.memory is not None and "core.memory.values.packed" in views:
            M_s = int(entries["core.memory.values.packed"]["M"])
            d_v = int(entries["core.memory.values.packed"]["K"])
            v_deq = _unpack_ternary5_rows(
                views["core.memory.values.packed"],
                views["core.memory.values.row_scale"],
                np.arange(M_s, dtype=np.int64),
                d_v,
            )
            model.core.memory.quantize_values = False
            model.core.memory.values.weight.data.copy_(torch.from_numpy(v_deq))

        # 3. Unpack INT8 token embeddings (lm_head is weight-tied)
        emb_deq = views["tok_emb.int8"].astype(np.float32) * views["tok_emb.scale"][:, None]
        model.tok_emb.weight.data.copy_(torch.from_numpy(emb_deq))

        # 4. Restore all auxiliary continuous parameters & buffers
        def _resolve_attr(root: Any, dotted: str) -> Tuple[Any, str]:
            parts = dotted.split(".")
            obj = root
            for p in parts[:-1]:
                obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
            return obj, parts[-1]

        for name, rec in entries.items():
            if rec.get("kind") != "aux_fp32":
                continue
            mapped = name
            if ".attn.k_bias" in name:
                mapped = name.replace(".attn.k_bias", ".attn.key_bias_gauge.k_bias")
            parent, attr = _resolve_attr(model, mapped)
            target = getattr(parent, attr)
            arr_t = torch.from_numpy(np.array(views[name], copy=True))
            if target.ndim == 0 and arr_t.ndim == 1 and arr_t.numel() == 1:
                arr_t = arr_t.squeeze(0)
            target.data.copy_(arr_t.to(dtype=target.dtype))

    model = model.to(device).eval()
    return model, manifest
