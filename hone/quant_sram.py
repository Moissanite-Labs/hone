"""H6: Native Gauge-Canonical Low-Bit Quantization (STE + PC-WSC Wishart Curvature) & C11 SRAM Engine.

Implements:
- GaugeQuantLinear:
    Unifies H2 (GaugeSphereLinear) and H6 (native 1.58-bit ternary / 2-bit / 4-bit spherical
    codebook QAT with STE and PC-WSC Wishart-regularized curvature H_a = H + aI).
    Supports matched un-gauged Euclidean quantization null (gauge_mode="euclidean",
    use_wishart_quant=False) for direct controlled ablation.
- HoneSRAMKernel:
    JIT-compiles packaged hone/csrc/hone_sram_lut.c via `gcc -O3 -march=native -shared -fPIC -std=c11`
    into a temporary cache directory (no .so committed to git) and exposes exact C11
    1.60-bpw ternary LUT, 2.00-bpw spherical Q2 LUT, 4.00-bpw Q4, BF16, and FP32 matvecs.
"""

from __future__ import annotations

import ctypes
import hashlib
from importlib import resources as importlib_resources
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge import GaugeSphereLinear


# Symmetric Lloyd-Max-style Gaussian/spherical codebooks
CODEBOOK_Q2 = (-1.5104, -0.4528, 0.4528, 1.5104)
CODEBOOK_Q4 = (
    -2.7326, -2.0690, -1.6180, -1.2562,
    -0.9423, -0.6568, -0.3880, -0.1284,
     0.1284,  0.3880,  0.6568,  0.9423,
     1.2562,  1.6180,  2.0690,  2.7326,
)


def _wishart_curvature_weights(
    act_sq_ema: torch.Tensor,
    a_rel: float = 0.05,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute diagonal PC-WSC Wishart curvature metric H_a = diag(h) + a * I.

    a = a_rel * mean(h) ensures strict positive definiteness and prevents rank collapse
    or outlier domination when solving for curvature-optimal codebook scales.
    """
    h = act_sq_ema.float().clamp_min(eps)
    a = a_rel * h.mean().clamp_min(eps)
    return h + a


def quantize_ternary_ste(
    w_unit: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    use_wishart: bool = True,
    a_rel: float = 0.05,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize rows to {-1, 0, +1} with analytical Wishart-weighted optimal row scale.

    Returns:
        w_q_ste: Differentiable STE quantized matrix (same shape as w_unit).
        q_int: Detached int8 ternary codes in {-1, 0, +1}.
        beta: Detached per-row analytical scale [out_features, 1].
    """
    wf = w_unit.float()
    # AbsMean threshold on canonical sphere rows: delta_i = 0.7 * mean(|w_i|)
    # Minimizes Gaussian/spherical MSE for ternary {-1, 0, +1} quantization.
    thresh = 0.7 * wf.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
    q_f = torch.where(wf > thresh, torch.ones_like(wf), torch.where(wf < -thresh, -torch.ones_like(wf), torch.zeros_like(wf)))

    if use_wishart and h_diag is not None:
        h_a = _wishart_curvature_weights(h_diag, a_rel=a_rel, eps=eps).view(1, -1)
        num = (h_a * wf * q_f).sum(dim=-1, keepdim=True)
        den = (h_a * q_f.pow(2)).sum(dim=-1, keepdim=True).clamp_min(eps)
    else:
        num = (wf * q_f).sum(dim=-1, keepdim=True)
        den = q_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps)

    beta = (num / den).clamp_min(0.0)
    w_q = beta * q_f
    w_q_ste = wf + (w_q - wf).detach()
    return w_q_ste.to(w_unit.dtype), q_f.detach().to(torch.int8), beta.detach()


def quantize_codebook_ste(
    w_unit: torch.Tensor,
    codebook: torch.Tensor,
    h_diag: Optional[torch.Tensor] = None,
    use_wishart: bool = True,
    a_rel: float = 0.05,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize rows to a symmetric spherical codebook with Wishart-optimal row scale.

    Returns:
        w_q_ste: Differentiable STE quantized matrix.
        q_idx: Detached uint8 codebook indices.
        beta: Detached per-row analytical scale [out_features, 1].
    """
    wf = w_unit.float()
    cb = codebook.to(device=wf.device, dtype=torch.float32)
    # Normalize rows to unit std so codebook levels match spherical coordinate distribution
    row_std = wf.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(eps)
    w_norm = wf / row_std
    # Nearest codebook entry per weight
    dists = (w_norm.unsqueeze(-1) - cb.view(1, 1, -1)).abs()
    q_idx = dists.argmin(dim=-1)
    q_vals = cb[q_idx]

    if use_wishart and h_diag is not None:
        h_a = _wishart_curvature_weights(h_diag, a_rel=a_rel, eps=eps).view(1, -1)
        num = (h_a * wf * q_vals).sum(dim=-1, keepdim=True)
        den = (h_a * q_vals.pow(2)).sum(dim=-1, keepdim=True).clamp_min(eps)
    else:
        num = (wf * q_vals).sum(dim=-1, keepdim=True)
        den = q_vals.pow(2).sum(dim=-1, keepdim=True).clamp_min(eps)

    beta = (num / den).clamp_min(0.0)
    w_q = beta * q_vals
    w_q_ste = wf + (w_q - wf).detach()
    return w_q_ste.to(w_unit.dtype), q_idx.detach().to(torch.uint8), beta.detach()


def quantize_euclidean_rtn_ste(
    w: torch.Tensor,
    quant_mode: str,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Matched H6 un-gauged Euclidean quantization null (raw AbsMax RTN without sphere gauge/Wishart)."""
    wf = w.float()
    if quant_mode == "ternary":
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
        q_f = torch.round((wf / scale).clamp(-1.0, 1.0))
        w_q = q_f * scale
        w_q_ste = wf + (w_q - wf).detach()
        return w_q_ste.to(w.dtype), q_f.detach().to(torch.int8), scale.detach()
    if quant_mode == "q2":
        cb = torch.tensor(CODEBOOK_Q2, device=wf.device, dtype=torch.float32)
        max_cb = float(cb.abs().max().item())
        scale = (wf.abs().amax(dim=-1, keepdim=True) / max_cb).clamp_min(eps)
        q_idx = ((wf / scale).unsqueeze(-1) - cb.view(1, 1, -1)).abs().argmin(dim=-1)
        w_q = cb[q_idx] * scale
        w_q_ste = wf + (w_q - wf).detach()
        return w_q_ste.to(w.dtype), q_idx.detach().to(torch.uint8), scale.detach()
    if quant_mode == "q4":
        cb = torch.tensor(CODEBOOK_Q4, device=wf.device, dtype=torch.float32)
        max_cb = float(cb.abs().max().item())
        scale = (wf.abs().amax(dim=-1, keepdim=True) / max_cb).clamp_min(eps)
        q_idx = ((wf / scale).unsqueeze(-1) - cb.view(1, 1, -1)).abs().argmin(dim=-1)
        w_q = cb[q_idx] * scale
        w_q_ste = wf + (w_q - wf).detach()
        return w_q_ste.to(w.dtype), q_idx.detach().to(torch.uint8), scale.detach()
    raise ValueError(f"Unsupported quant_mode: {quant_mode}")


class GaugeQuantLinear(GaugeSphereLinear):
    """Unified H2 + H6 Linear layer supporting gauge-canonical low-bit QAT and matched nulls."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gauge_mode: str = "sphere",
        quant_mode: str = "none",
        use_wishart_quant: bool = True,
        wishart_a_rel: float = 0.05,
        ema_decay: float = 0.95,
        per_channel_scale: bool = True,
        init_scale: float = 1.0,
        eps: float = 1e-8,
        spectral_bound: float = 0.0,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
            gauge_mode=gauge_mode,
            per_channel_scale=per_channel_scale,
            init_scale=init_scale,
            eps=eps,
        )
        if quant_mode not in ("none", "ternary", "q2", "q4"):
            raise ValueError(f"Unsupported quant_mode: {quant_mode}")
        self.quant_mode = quant_mode
        self.use_wishart_quant = use_wishart_quant
        self.wishart_a_rel = wishart_a_rel
        self.ema_decay = ema_decay
        self.spectral_bound = float(spectral_bound)

        self.register_buffer("act_sq_ema", torch.ones(in_features, dtype=torch.float32))
        self.register_buffer("cb_q2", torch.tensor(CODEBOOK_Q2, dtype=torch.float32), persistent=False)
        self.register_buffer("cb_q4", torch.tensor(CODEBOOK_Q4, dtype=torch.float32), persistent=False)
        self._defer_ema_update: bool = False
        self._pending_x2_sum: Optional[torch.Tensor] = None
        self._pending_x2_count: int = 0

    @torch.no_grad()
    def _update_curvature_ema(self, x: torch.Tensor) -> None:
        if not self.training or self.quant_mode == "none" or not self.use_wishart_quant:
            return
        x2 = x.detach().float().pow(2).reshape(-1, self.in_features).mean(dim=0)
        if self._defer_ema_update:
            if self._pending_x2_sum is None:
                self._pending_x2_sum = x2.clone()
            else:
                self._pending_x2_sum.add_(x2)
            self._pending_x2_count += 1
        else:
            self.act_sq_ema.mul_(self.ema_decay).add_(x2, alpha=1.0 - self.ema_decay)

    @torch.no_grad()
    def flush_curvature_ema(self) -> None:
        """Apply deferred curvature observations once after a full iterative forward pass."""
        if self._pending_x2_count > 0 and self._pending_x2_sum is not None:
            mean_x2 = self._pending_x2_sum / float(self._pending_x2_count)
            self.act_sq_ema.mul_(self.ema_decay).add_(mean_x2, alpha=1.0 - self.ema_decay)
        self._pending_x2_sum = None
        self._pending_x2_count = 0

    def _quantized_weight_and_codes(self) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.quant_mode == "none":
            return self.effective_weight(), None, None

        if self.gauge_mode == "euclidean" and not self.use_wishart_quant:
            # Pure un-gauged Euclidean quantization null
            return quantize_euclidean_rtn_ste(self.weight, self.quant_mode, eps=self.eps)

        w_unit, gauge_scale = self.get_unit_weight_and_scale()
        h_diag = self.act_sq_ema if self.use_wishart_quant else None
        if self.quant_mode == "ternary":
            w_q_unit, codes, beta = quantize_ternary_ste(
                w_unit, h_diag=h_diag, use_wishart=self.use_wishart_quant, a_rel=self.wishart_a_rel, eps=self.eps
            )
        elif self.quant_mode == "q2":
            w_q_unit, codes, beta = quantize_codebook_ste(
                w_unit, self.cb_q2, h_diag=h_diag, use_wishart=self.use_wishart_quant, a_rel=self.wishart_a_rel, eps=self.eps
            )
        else:
            w_q_unit, codes, beta = quantize_codebook_ste(
                w_unit, self.cb_q4, h_diag=h_diag, use_wishart=self.use_wishart_quant, a_rel=self.wishart_a_rel, eps=self.eps
            )

        if gauge_scale is not None:
            w_eff = w_q_unit * gauge_scale
            total_scale = (beta * gauge_scale).squeeze(-1)
        else:
            w_eff = w_q_unit
            total_scale = beta.squeeze(-1)
        return w_eff.to(self.weight.dtype), codes, total_scale.detach()

    def export_quantized_numpy(self) -> Dict[str, np.ndarray]:
        """Export packed-ready integer codes + exact per-row float32 scale for C11 SRAM engine."""
        with torch.no_grad():
            w_eff, codes, total_scale = self._quantized_weight_and_codes()
            out: Dict[str, np.ndarray] = {
                "w_fp32": w_eff.detach().cpu().float().numpy().copy(),
                "mode": np.array(self.quant_mode),
            }
            if codes is not None and total_scale is not None:
                out["codes"] = codes.detach().cpu().numpy().copy()
                out["row_scale"] = total_scale.detach().cpu().float().numpy().reshape(-1).copy()
            return out

    def _apply_spectral_bound(self, w_eff: torch.Tensor) -> torch.Tensor:
        """Exact largest-singular-value cap guaranteeing ||W||_2 <= spectral_bound."""
        if self.spectral_bound <= 0.0:
            return w_eff
        wf = w_eff.float()
        with torch.no_grad():
            u_mat, s_vals, vh_mat = torch.linalg.svd(wf.detach(), full_matrices=False)
            s_exact = s_vals[0]
            u1 = u_mat[:, 0]
            v1 = vh_mat[0, :]
        sigma_rayleigh = torch.dot(u1, torch.mv(wf, v1)).abs()
        # Forward value uses the exact largest singular value s_exact while preserving
        # the exact operator-norm subgradient u1 v1^T (finite even for zero or degenerate spectra).
        sigma = sigma_rayleigh + (s_exact - sigma_rayleigh).detach()
        scale = torch.clamp(sigma / float(self.spectral_bound), min=1.0)
        return (wf / scale).to(w_eff.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Quantise using the prior-step curvature EMA BEFORE recording current-batch statistics
        # so train-mode logits at position t have zero dependence on future tokens t' > t or other batch rows.
        w_eff, _, _ = self._quantized_weight_and_codes()
        if self.spectral_bound > 0.0:
            w_eff = self._apply_spectral_bound(w_eff)
        w_eff = w_eff.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        out = F.linear(x, w_eff, b)
        self._update_curvature_ema(x)
        return out


# --------------------------------------------------------------------------- #
# C11 SRAM-Resident LUT Engine (JIT-compiled via gcc -O3 -march=native)       #
# --------------------------------------------------------------------------- #

_C_LIB_CACHE: Optional[ctypes.CDLL] = None


def _c_source_path() -> Path:
    return Path(__file__).resolve().parent / "csrc" / "hone_sram_lut.c"


def _read_c_source_bytes() -> bytes:
    """Read the packaged C11 SRAM kernel source from the installed `hone` package."""
    try:
        res = importlib_resources.files("hone").joinpath("csrc", "hone_sram_lut.c")
        return res.read_bytes()
    except (FileNotFoundError, ModuleNotFoundError, TypeError):
        src = _c_source_path()
        if not src.exists():
            raise FileNotFoundError(f"Packaged C11 SRAM kernel source missing: {src}")
        return src.read_bytes()


def load_sram_c_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """JIT-compile and load packaged hone/csrc/hone_sram_lut.c into a temp cache (~50 ms)."""
    global _C_LIB_CACHE
    if _C_LIB_CACHE is not None and not force_rebuild:
        return _C_LIB_CACHE

    src_bytes = _read_c_source_bytes()
    src_hash = hashlib.sha256(src_bytes).hexdigest()[:16]
    cache_dir = Path(tempfile.gettempdir()) / "hone_c11_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"libhone_sram_{src_hash}.so"

    if force_rebuild or not so_path.exists():
        # Materialize the packaged source into cache_dir so builds work from unpacked or zipped wheels.
        staged_src = cache_dir / f"hone_sram_lut_{src_hash}_{os.getpid()}.c"
        staged_src.write_bytes(src_bytes)
        tmp_so = cache_dir / f"libhone_sram_{src_hash}_{os.getpid()}.so"
        try:
            cmd = [
                "gcc", "-O3", "-march=native", "-shared", "-fPIC", "-std=c11",
                "-Wall", "-Wextra", "-Werror",
                str(staged_src), "-o", str(tmp_so), "-lm",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode != 0:
                # Fallback without -march=native on heterogeneous/restricted builders
                cmd_fb = [
                    "gcc", "-O3", "-shared", "-fPIC", "-std=c11",
                    "-Wall", "-Wextra",
                    str(staged_src), "-o", str(tmp_so), "-lm",
                ]
                res2 = subprocess.run(cmd_fb, capture_output=True, text=True, check=False)
                if res2.returncode != 0:
                    raise RuntimeError(f"C11 compilation failed:\n{res.stderr}\n{res2.stderr}")
            os.replace(tmp_so, so_path)
        finally:
            try:
                staged_src.unlink(missing_ok=True)
            except OSError:
                pass

    lib = ctypes.CDLL(str(so_path))
    _configure_ctypes_signatures(lib)
    _C_LIB_CACHE = lib
    return lib


def _configure_ctypes_signatures(lib: ctypes.CDLL) -> None:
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

    lib.hone_pack_q2_4.argtypes = [c_u8_p, c_u8_p, c_int, c_int]
    lib.hone_pack_q2_4.restype = None

    lib.hone_q2_4pack_lut_matvec.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int]
    lib.hone_q2_4pack_lut_matvec.restype = None

    lib.hone_pack_q4_2.argtypes = [c_u8_p, c_u8_p, c_int, c_int]
    lib.hone_pack_q4_2.restype = None

    lib.hone_q4_2pack_matvec.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int]
    lib.hone_q4_2pack_matvec.restype = None

    lib.hone_bench_fp32_iters.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_fp32_iters.restype = ctypes.c_float

    lib.hone_bench_bf16_iters.argtypes = [c_u16_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_bf16_iters.restype = ctypes.c_float

    lib.hone_bench_ternary5_iters.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_ternary5_iters.restype = ctypes.c_float

    lib.hone_bench_q2_iters.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_q2_iters.restype = ctypes.c_float

    lib.hone_bench_q4_iters.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int]
    lib.hone_bench_q4_iters.restype = ctypes.c_float

    lib.hone_bench_bank_fp32.argtypes = [c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_fp32.restype = ctypes.c_float

    lib.hone_bench_bank_bf16.argtypes = [c_u16_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_bf16.restype = ctypes.c_float

    lib.hone_bench_bank_ternary5.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_ternary5.restype = ctypes.c_float

    lib.hone_bench_bank_q2.argtypes = [c_u8_p, c_f32_p, c_f32_p, c_f32_p, c_f32_p, c_int, c_int, c_int, c_int]
    lib.hone_bench_bank_q2.restype = ctypes.c_float


class HoneSRAMKernel:
    """High-level NumPy wrapper over the C11 SRAM-resident LUT matvec engine."""

    def __init__(self, force_rebuild: bool = False) -> None:
        self.lib = load_sram_c_lib(force_rebuild=force_rebuild)

    def pack_ternary_5(self, q_int8: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(q_int8, dtype=np.int8)
        M, K = q.shape
        G = (K + 4) // 5
        packed = np.empty((M, G), dtype=np.uint8)
        self.lib.hone_pack_ternary_5(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(M), int(K),
        )
        return packed

    def ternary_matvec(self, packed: np.ndarray, row_scale: np.ndarray, x: np.ndarray, K: int) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        s = np.ascontiguousarray(row_scale, dtype=np.float32)
        xv = np.ascontiguousarray(x, dtype=np.float32)
        M = p.shape[0]
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_ternary_5pack_lut_matvec(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(K),
        )
        return y

    def pack_q2_4(self, q_idx: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(q_idx, dtype=np.uint8)
        M, K = q.shape
        G = (K + 3) // 4
        packed = np.empty((M, G), dtype=np.uint8)
        self.lib.hone_pack_q2_4(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(M), int(K),
        )
        return packed

    def q2_matvec(
        self,
        packed: np.ndarray,
        row_scale: np.ndarray,
        x: np.ndarray,
        K: int,
        codebook: Tuple[float, ...] = CODEBOOK_Q2,
    ) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        cb = np.ascontiguousarray(codebook, dtype=np.float32)
        s = np.ascontiguousarray(row_scale, dtype=np.float32)
        xv = np.ascontiguousarray(x, dtype=np.float32)
        M = p.shape[0]
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_q2_4pack_lut_matvec(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(K),
        )
        return y

    def pack_q4_2(self, q_idx: np.ndarray) -> np.ndarray:
        q = np.ascontiguousarray(q_idx, dtype=np.uint8)
        M, K = q.shape
        G = (K + 1) // 2
        packed = np.empty((M, G), dtype=np.uint8)
        self.lib.hone_pack_q4_2(
            q.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            packed.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(M), int(K),
        )
        return packed

    def q4_matvec(
        self,
        packed: np.ndarray,
        row_scale: np.ndarray,
        x: np.ndarray,
        K: int,
        codebook: Tuple[float, ...] = CODEBOOK_Q4,
    ) -> np.ndarray:
        p = np.ascontiguousarray(packed, dtype=np.uint8)
        cb = np.ascontiguousarray(codebook, dtype=np.float32)
        s = np.ascontiguousarray(row_scale, dtype=np.float32)
        xv = np.ascontiguousarray(x, dtype=np.float32)
        M = p.shape[0]
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_q4_2pack_matvec(
            p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            cb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(K),
        )
        return y

    def fp32_matvec(self, W: np.ndarray, x: np.ndarray) -> np.ndarray:
        wf = np.ascontiguousarray(W, dtype=np.float32)
        xv = np.ascontiguousarray(x, dtype=np.float32)
        M, K = wf.shape
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_fp32_matvec(
            wf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(K),
        )
        return y

    def bf16_matvec(self, W_f32: np.ndarray, x: np.ndarray) -> np.ndarray:
        wf = np.ascontiguousarray(W_f32, dtype=np.float32)
        w_u32 = wf.view(np.uint32)
        # Round-to-nearest-even FP32 -> BF16
        w_bf16 = np.ascontiguousarray(((w_u32 + 0x7FFF + ((w_u32 >> 16) & 1)) >> 16).astype(np.uint16))
        xv = np.ascontiguousarray(x, dtype=np.float32)
        M, K = wf.shape
        y = np.empty(M, dtype=np.float32)
        self.lib.hone_bf16_matvec(
            w_bf16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            xv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            int(M), int(K),
        )
        return y
