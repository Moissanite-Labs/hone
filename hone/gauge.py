"""H2: Canonical Quotient-Manifold Weight & Activation Geometry + 0-bpw KeyBiasGauge.

Implements:
- SphereRMSNorm: Exact projection onto the canonical sphere sqrt(d) * S^{d-1},
  eliminating radial activation gauge drift.
- StandardRMSNorm: Standard per-channel gain RMSNorm for baseline / H2 null.
- GaugeSphereLinear: Row-wise unit-sphere weight factorization W_eff = diag(s) * W_hat
  with ||W_hat[i, :]||_2 = 1, invariant to arbitrary positive row rescalings W -> D W.
- RotaryCache & apply_rope: Exact 2D rotary position embeddings.
- KeyBiasGauge: Exact 0-bpw linear-RoPE key bias separation:
      RoPE_t(W_k h_t + b_k) = RoPE_t(W_k h_t) + RoPE_t(b_k)
  plus exact post-RoPE softmax constant-key-shift canonicalization.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardRMSNorm(nn.Module):
    """Standard RMSNorm with learnable per-channel gain gamma (baseline / H2 null)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = (xf * inv_rms) * self.weight.float()
        return out.to(orig_dtype)


class SphereRMSNorm(nn.Module):
    """Canonical quotient-manifold sphere projection x -> sqrt(d) * x / (||x||_2 + eps).

    Eliminates per-channel radial gauge drift by fixing activations onto the canonical
    sphere of radius sqrt(d) (unit RMS). Optional single scalar radius alpha preserves
    strict isotropy across all d coordinates.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-8,
        learnable_scale: bool = False,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.sqrt_d = math.sqrt(float(dim))
        if learnable_scale:
            self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale), dtype=torch.float32))
        else:
            self.register_parameter("log_scale", None)
            self.register_buffer("fixed_scale", torch.tensor(float(init_scale), dtype=torch.float32))

    @property
    def scale(self) -> torch.Tensor:
        if self.log_scale is not None:
            return torch.exp(self.log_scale)
        return self.fixed_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x if orig_dtype == torch.float64 else x.float()
        norm = torch.linalg.vector_norm(xf, ord=2, dim=-1, keepdim=True)
        # Strict sphere projection: ||x_hat||_2 = sqrt(d) * scale
        x_hat = xf * (self.sqrt_d / (norm + self.eps))
        out = x_hat * self.scale.to(xf.dtype)
        return out.to(orig_dtype)


def make_norm(dim: int, use_sphere_norm: bool, eps: float = 1e-8, learnable_scale: bool = False) -> nn.Module:
    if use_sphere_norm:
        return SphereRMSNorm(dim=dim, eps=eps, learnable_scale=learnable_scale)
    return StandardRMSNorm(dim=dim, eps=max(eps, 1e-6))


class GaugeSphereLinear(nn.Module):
    """Linear layer with exact row-wise quotient-sphere factorization W_eff = diag(s) * W_hat.

    In gauge_mode="sphere":
        Each row w_i of self.weight is projected onto S^{d_in - 1}:
            w_hat_i = w_i / (||w_i||_2 + eps)
        and multiplied by an explicit factored gauge scale s_i = exp(log_scale_i).
        Consequently, multiplying any row w_i by any positive constant c_i > 0 leaves
        the effective linear map W_eff = diag(s) * W_hat IDENTICAL up to eps/c_i.

    In gauge_mode="euclidean" (matched H2 null):
        Standard unconstrained linear map W x (+ b) with no sphere normalization.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        gauge_mode: str = "sphere",
        per_channel_scale: bool = True,
        init_scale: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if gauge_mode not in ("sphere", "euclidean"):
            raise ValueError(f"Unsupported gauge_mode: {gauge_mode}")
        self.in_features = in_features
        self.out_features = out_features
        self.gauge_mode = gauge_mode
        self.per_channel_scale = per_channel_scale
        self.eps = eps

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        if gauge_mode == "sphere":
            scale_shape = (out_features, 1) if per_channel_scale else (1, 1)
            self.log_scale = nn.Parameter(
                torch.full(scale_shape, math.log(max(init_scale, 1e-6)), dtype=torch.float32)
            )
        else:
            self.register_parameter("log_scale", None)

        self._reset_parameters(init_scale)

    def _reset_parameters(self, init_scale: float) -> None:
        if self.gauge_mode == "sphere":
            # Uniform Haar-isotropic random unit vectors on S^{d_in - 1}
            nn.init.normal_(self.weight, mean=0.0, std=1.0)
            with torch.no_grad():
                norms = torch.linalg.vector_norm(self.weight.data, ord=2, dim=-1, keepdim=True)
                self.weight.data.div_(norms.clamp_min(self.eps))
        else:
            std = init_scale / math.sqrt(float(self.in_features))
            nn.init.normal_(self.weight, mean=0.0, std=std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    @torch.no_grad()
    def project_weights_(self) -> None:
        """Exact Riemannian retraction of raw weight rows back onto S^{d_in - 1}."""
        if self.gauge_mode != "sphere":
            return
        norms = torch.linalg.vector_norm(self.weight.data.float(), ord=2, dim=-1, keepdim=True)
        self.weight.data.copy_((self.weight.data.float() / norms.clamp_min(self.eps)).to(self.weight.dtype))

    def get_unit_weight_and_scale(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Returns (W_hat, s) where W_eff = s * W_hat in sphere mode, or (W, None) in euclidean."""
        if self.gauge_mode == "sphere":
            wf = self.weight.float()
            norms = torch.linalg.vector_norm(wf, ord=2, dim=-1, keepdim=True)
            w_hat = wf / (norms + self.eps)
            scale = torch.exp(self.log_scale.float().clamp(-6.0, 6.0))
            return w_hat, scale
        return self.weight, None

    def effective_weight(self) -> torch.Tensor:
        if self.gauge_mode == "sphere":
            w_hat, scale = self.get_unit_weight_and_scale()
            return (w_hat * scale).to(self.weight.dtype)
        return self.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.effective_weight().to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w_eff, b)


class RotaryCache(nn.Module):
    """Precomputed exact cos/sin RoPE tables supporting arbitrary prefix slices."""

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)  # [T, head_dim // 2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)
        self.max_seq_len = seq_len

    def get_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
        sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply exact 2D rotary embedding to tensor x of shape [..., T, head_dim].

    cos, sin have shape [T, head_dim // 2].
    """
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    xf = x.to(work_dtype)
    cf = cos.to(work_dtype)
    sf = sin.to(work_dtype)
    # Reshape broadcasting cos/sin to match leading dims of x: [..., T, d/2]
    while cf.ndim < xf.ndim:
        cf = cf.unsqueeze(0)
        sf = sf.unsqueeze(0)
    x_even = xf[..., 0::2]
    x_odd = xf[..., 1::2]
    out_even = x_even * cf - x_odd * sf
    out_odd = x_even * sf + x_odd * cf
    out = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return out.to(orig_dtype)


class KeyBiasGauge(nn.Module):
    """Exact 0-bpw linear-RoPE key bias gauge separation.

    Exploits the exact linearity of RoPE_t at each sequence position t:
        RoPE_t(k_sig_t + b_k) == RoPE_t(k_sig_t) + RoPE_t(b_k)

    Keeping b_k separate from the linear projection keeps k_sig_t centered and outlier-free
    for low-bit storage/KV quantization at 0 bits per token, while reconstructing the exact
    rotated key analytically. Also provides exact post-RoPE softmax shift canonicalization.
    """

    def __init__(self, n_kv_heads: int, head_dim: int, enabled: bool = True) -> None:
        super().__init__()
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.enabled = enabled
        if enabled:
            self.k_bias = nn.Parameter(torch.zeros(n_kv_heads, head_dim))
        else:
            self.register_parameter("k_bias", None)

    def rotate_and_add_bias(
        self,
        k_sig: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Apply RoPE to centered key signal k_sig [B, H_kv, T, d_h] and add RoPE_t(b_k)."""
        k_rot = apply_rope(k_sig, cos, sin)
        if not self.enabled or self.k_bias is None:
            return k_rot
        # Broadcast b_k: [1, H_kv, T, d_h] via [1, H_kv, 1, d_h] rotated by [T, d_h/2]
        seq_len = k_sig.shape[-2]
        b_exp = self.k_bias.to(k_sig.dtype).view(1, self.n_kv_heads, 1, self.head_dim).expand(1, self.n_kv_heads, seq_len, self.head_dim)
        b_rot = apply_rope(b_exp, cos, sin)
        return k_rot + b_rot

    @staticmethod
    def canonicalize_post_rope_shift(k_rot: torch.Tensor, shift: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Subtract a position-independent post-RoPE key vector c (default: sequence centroid).

        In softmax attention, replacing k_n -> k_n - c shifts all logits for query m by the
        constant -q_m^T c across all key positions n, leaving softmax weights invariant.
        """
        if shift is None:
            shift = k_rot.mean(dim=-2, keepdim=True)
        return k_rot - shift
