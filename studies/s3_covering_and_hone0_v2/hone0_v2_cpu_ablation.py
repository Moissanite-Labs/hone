"""CPU-Only PyTorch 3-Seed Root-Cause Diagnosis & Iso-Byte Hone-0 v2 Remedy Ablation.

Isolates the four mathematical mechanisms driving Hone-0 Scale-2's +25.15%..+28.32%
language-modelling perplexity gap against dense BF16, and verifies an iso-byte Hone-0 v2
remedy strictly within Hone-0's quantized byte budget on real in-repository prose:
  - M1: Output-sphere unit-RMS logit-temperature & channel-anisotropy lockout
        (`SphereRMSNorm(learnable_scale=False)` tied to unit-sphere/decayed embeddings).
  - M2: H5 surprise-reweighted objective (`alpha = 1.0`) acting as a strictly improper
        scoring rule on multi-token LM sequences (`T = 256`), whereas single-target
        algorithmic reasoning (`seq_valid = 1`) sets `w == 1.0` identically.
  - M3: 1D deadzone ternary (`42.3%` zeroed weights) + unscaled identity STE Jacobian
        mismatch + uncentered post-RoPE key-bias mean drift -> fixed by 2.00-bpw
        `600-cell+8` shape-gain quantization (`1 KiB` L1 LUT) + tangent-scale STE.
  - M4: Core-vs-memory bit starvation (`49.25%` of quantized weights in static H1 memory
        receiving `1.8%` router weight) -> fixed at <= Hone-0 bytes by reallocating
        half of static memory slots to upgrade all active shared-core weights to 2.00 bpw.

Zero GPU (`CUDA_VISIBLE_DEVICES=""`), <350 MiB RSS, zero bare `assert`s, zero external data.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"ABLATION_VERIFICATION_FAILED: {msg}")


# ============================================================================ #
# 1. Exact 64-Pair Antipodal 600-Cell+8 Shape-Gain Codebook (2.0000 bpw, 1KiB) #
# ============================================================================ #

def build_antipodal_600cell_64() -> torch.Tensor:
    """64 antipodal unit representatives on S^3 (60 pairs of regular 600-cell +
    4 pairs of dual 120-cell tetrahedral deep holes -> 128 unit directions = 7 bits).
    Combined with 1 sign bit (included in 7 bits) + 1 radial Chi(4) gain bit = 8 bits / 4D = 2.0000 bpw.
    """
    pts: List[List[float]] = []
    # 4 positive axis vectors
    for i in range(4):
        v = [0.0, 0.0, 0.0, 0.0]
        v[i] = 1.0
        pts.append(v)
    # 8 hypercube half-integers with first coord +0.5
    for signs in itertools.product((-0.5, 0.5), repeat=3):
        pts.append([0.5, signs[0], signs[1], signs[2]])
    # 48 even permutations of (+/-phi/2, +/-1/2, +/-1/(2*phi), 0) with first non-zero coord > 0
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    iphi = 0.5 * (math.sqrt(5.0) - 1.0)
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
                    base = [s0 * 0.5 * phi, s1 * 0.5, s2 * 0.5 * iphi, 0.0]
                    v = [0.0, 0.0, 0.0, 0.0]
                    for idx, target in enumerate(p):
                        v[target] = base[idx]
                    for coord in v:
                        if abs(coord) > 1e-9:
                            if coord > 0.0:
                                pts.append(v)
                            break
    # 4 dual 120-cell deep-hole representatives with first coord > 0
    s5 = math.sqrt(5.0)
    a, b = 7.0 + 3.0 * s5, 1.0 + s5
    for sg in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        arr = np.array([a, sg[0] * b, sg[1] * b, sg[2] * b], dtype=np.float64)
        arr /= np.linalg.norm(arr)
        pts.append(arr.tolist())
    require(len(pts) == 64, f"Expected 64 antipodal representatives, got {len(pts)}")
    t = torch.tensor(pts, dtype=torch.float32)
    require(bool(torch.allclose(t.norm(dim=-1), torch.ones(64), atol=1e-6)), "600-cell reps not unit norm")
    return t


CB_600_ANTIPODAL_64 = build_antipodal_600cell_64()
CHI4_GAIN_LO = 1.356056
CHI4_GAIN_HI = 2.430043
CHI4_GAIN_MID = 0.5 * (CHI4_GAIN_LO + CHI4_GAIN_HI)


# ============================================================================ #
# 2. Single-Target Identity & Global-Expectation H5 Surrogate Illustration     #
# ============================================================================ #

def illustrate_h5_surrogate_fixed_point(alpha: float = 1.0) -> Dict[str, Any]:
    """Numerical illustration for a global-expectation fixed-point surrogate on
    V=8,192 Zipfian conditionals, paired with the exact single-target Suite-B
    identity (seq_valid=1 => p_bar_i == p_err_{i,t*} => w == 1.0).

    Scope note: the fixed-point loop below uses one global expectation for p_bar
    and updates q from fixed weighted targets. The implemented training loss
    (`compute_lm_loss`) instead centres each sequence and renormalises after
    clipping with weights detached, so this calculation is a numerical
    illustration for the surrogate rather than an exact Bayes-optimum proof for
    the implemented rule.
    """
    ranks = np.arange(1, 8193, dtype=np.float64)
    rng = np.random.default_rng(42)
    # Multi-position Zipfian toy mixing peaked positions (s~1.7..2.3) and flatter slots (s~1.1..1.4)
    exponents = rng.uniform(1.15, 2.25, size=(256, 1))
    P = 1.0 / (ranks[None, :] ** exponents)
    P /= np.sum(P, axis=1, keepdims=True)
    true_ce = float(-np.mean(np.sum(P * np.log(P + 1e-30), axis=1)))
    true_ppl = math.exp(true_ce)

    q = P.copy()
    for _ in range(30):
        p_bar = float(np.mean(np.sum(P * (1.0 - q), axis=1)))
        w_y = np.maximum(0.1, 1.0 + alpha * ((1.0 - q) - p_bar))
        q = P * w_y
        q /= np.sum(q, axis=1, keepdims=True)
    tilted_ce = float(-np.mean(np.sum(P * np.log(q + 1e-30), axis=1)))
    tilted_ppl = math.exp(tilted_ce)
    kl_nats = tilted_ce - true_ce
    require(kl_nats > 0.01, f"H5 surrogate fixed-point KL shift must be strictly positive, got {kl_nats}")

    # Single-target Suite-B identity: seq_valid == 1 => p_bar_i == p_err_{i, t*} => w == 1.0
    p_err_single = 0.37
    w_single = 1.0 + alpha * (p_err_single - p_err_single)
    require(abs(w_single - 1.0) == 0.0, "Suite-B single-target weight must equal 1.0 identically")

    return {
        "scope_note": (
            "Numerical illustration for a global-expectation fixed-point surrogate "
            "(single global p_bar, fixed weighted targets); not an exact Bayes-optimum "
            "proof for compute_lm_loss, which centres each sequence and renormalises "
            "after clipping with weights detached."
        ),
        "true_entropy_ce_nats": round(true_ce, 6),
        "true_oracle_ppl": round(true_ppl, 4),
        "surrogate_alpha1_tilted_ce_nats": round(tilted_ce, 6),
        "surrogate_alpha1_tilted_ppl": round(tilted_ppl, 4),
        "surrogate_kl_shift_nats": round(kl_nats, 6),
        "surrogate_ppl_shift_pct": round((tilted_ppl / true_ppl - 1.0) * 100.0, 2),
        "suite_b_single_target_identity_weight": 1.0,
    }


# ============================================================================ #
# 3. Deterministic Leak-Free In-Repository Word+Byte Tokenizer (V = 512)       #
# ============================================================================ #

def load_in_repo_lm_dataset(repo_root: Path, seq_len: int = 32) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, int]]:
    """Build deterministic train/val token tensors from in-repository technical prose.
    Vocabulary (256 raw bytes + 256 top word tokens = 512) is fitted strictly on the
    85% training prefix so zero validation statistics leak into tokenization.
    """
    candidates = [
        repo_root / "README.md",
        repo_root / "docs" / "ARCHITECTURE.md",
        repo_root / "docs" / "COMPUTE_ROADMAP.md",
        repo_root / "docs" / "PREREGISTRATION.md",
    ]
    chunks: List[str] = []
    for p in candidates:
        if p.is_file():
            chunks.append(p.read_text(encoding="utf-8"))
    raw_text = "\n\n".join(chunks)
    require(len(raw_text) >= 40000, f"Expected >=40 KB of in-repo prose, found {len(raw_text)} B")

    split_char = int(len(raw_text) * 0.85)
    train_txt = raw_text[:split_char]
    val_txt = raw_text[split_char:]

    # Fit top-256 frequent multi-char tokens strictly on train_txt
    token_pat = re.compile(r" ?[A-Za-z_][A-Za-z0-9_]{1,15}| ?[0-9]{2,6}")
    counts: Dict[str, int] = {}
    for m in token_pat.finditer(train_txt):
        tok = m.group(0)
        counts[tok] = counts.get(tok, 0) + 1
    top_words = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:256]
    word_to_id = {w: 256 + idx for idx, (w, _) in enumerate(top_words)}

    def encode_split(txt: str) -> List[int]:
        ids: List[int] = []
        pos = 0
        for m in token_pat.finditer(txt):
            s, e = m.span()
            if s > pos:
                ids.extend(txt[pos:s].encode("utf-8"))
            w = m.group(0)
            wid = word_to_id.get(w)
            if wid is not None:
                ids.append(wid)
            else:
                ids.extend(w.encode("utf-8"))
            pos = e
        if pos < len(txt):
            ids.extend(txt[pos:].encode("utf-8"))
        return ids

    tr_ids = encode_split(train_txt)
    va_ids = encode_split(val_txt)
    w_len = seq_len + 1
    # Stride-16 overlapping windows on train, non-overlapping windows on held-out val
    tr_seqs = [tr_ids[i : i + w_len] for i in range(0, len(tr_ids) - w_len, 16)]
    va_seqs = [va_ids[i : i + w_len] for i in range(0, len(va_ids) - w_len, seq_len)]
    require(len(tr_seqs) >= 400 and len(va_seqs) >= 60, "insufficient train/val sequences")

    tr_t = torch.tensor(tr_seqs, dtype=torch.long)
    va_t = torch.tensor(va_seqs, dtype=torch.long)
    meta = {
        "vocab_size": 512,
        "seq_len": seq_len,
        "train_tokens": len(tr_ids),
        "val_tokens": len(va_ids),
        "train_windows": int(tr_t.shape[0]),
        "val_windows": int(va_t.shape[0]),
    }
    return tr_t, va_t, meta


# ============================================================================ #
# 4. Hone-0 vs Hone-0 v2 vs Dense Matched Baseline Architecture                #
# ============================================================================ #

class SphereNorm(nn.Module):
    def __init__(self, dim: int, learnable_gain: bool = False, init_gain: float = 1.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.sqrt_d = math.sqrt(float(dim))
        self.eps = eps
        if learnable_gain:
            self.gain = nn.Parameter(torch.full((dim,), float(init_gain)))
        else:
            self.register_buffer("gain", torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
        return x * (self.sqrt_d / (norm + self.eps)) * self.gain


class GaugeQuantSphereLinear(nn.Module):
    """Exact unit-sphere Wishart-weighted QAT linear layer supporting:
      - `fp32` (dense BF16-equivalent baseline control)
      - `ternary_hone0` (1D 0.7*mean(|w|) deadzone ternary, 5 trits/byte + FP32 row scale)
      - `cell600_2bpw` (4D 600-cell+8 7b direction + 1b Chi(4) radial gain = 1 byte/4w + FP32 row scale)
    """

    def __init__(
        self,
        in_f: int,
        out_f: int,
        mode: str,
        tangent_ste: bool = False,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        require(in_f % 4 == 0, "in_f must be divisible by 4")
        self.in_f = in_f
        self.out_f = out_f
        self.mode = mode
        self.tangent_ste = tangent_ste
        w = torch.randn(out_f, in_f)
        w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        self.weight = nn.Parameter(w)
        self.log_scale = nn.Parameter(torch.full((out_f, 1), math.log(max(init_scale, 1e-4))))
        self.register_buffer("act_sq_ema", torch.ones(in_f))

    def quantized_bytes(self) -> int:
        if self.mode == "fp32":
            return self.out_f * self.in_f * 2  # BF16 reference bytes
        if self.mode == "ternary_hone0":
            return self.out_f * ((self.in_f + 4) // 5) + self.out_f * 4
        if self.mode == "cell600_2bpw":
            return self.out_f * (self.in_f // 4) + self.out_f * 4
        raise ValueError(f"Unknown mode: {self.mode}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_unit = self.weight / self.weight.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        g_scale = torch.exp(self.log_scale.clamp(-6.0, 6.0))
        if self.mode == "fp32":
            return F.linear(x, w_unit * g_scale)

        h_a = self.act_sq_ema + 0.05 * self.act_sq_ema.mean()
        if self.mode == "ternary_hone0":
            tau = 0.7 * w_unit.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
            q_f = torch.where(
                w_unit > tau,
                torch.ones_like(w_unit),
                torch.where(w_unit < -tau, -torch.ones_like(w_unit), torch.zeros_like(w_unit)),
            )
        elif self.mode == "cell600_2bpw":
            row_std = w_unit.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
            w4 = (w_unit / row_std).reshape(-1, 4)
            dots = w4 @ CB_600_ANTIPODAL_64.t()  # [N_blocks, 64]
            abs_dots = dots.abs()
            max_proj, best_idx = abs_dots.max(dim=-1)
            chosen_dot = dots.gather(1, best_idx.unsqueeze(1)).squeeze(1)
            signs = torch.where(chosen_dot >= 0.0, 1.0, -1.0)
            gains = torch.where(max_proj >= CHI4_GAIN_MID, CHI4_GAIN_HI, CHI4_GAIN_LO)
            u4 = CB_600_ANTIPODAL_64[best_idx] * (signs * gains).unsqueeze(1)
            q_f = u4.reshape(self.out_f, self.in_f) * row_std
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        num = (h_a.unsqueeze(0) * w_unit * q_f).sum(dim=-1, keepdim=True)
        den = (h_a.unsqueeze(0) * q_f.pow(2)).sum(dim=-1, keepdim=True).clamp_min(1e-8)
        beta = (num / den).clamp_min(0.0)
        w_q = beta * q_f

        if self.tangent_ste:
            gain_match = (
                w_q.detach().norm(dim=-1, keepdim=True)
                / w_unit.detach().norm(dim=-1, keepdim=True).clamp_min(1e-8)
            )
            w_ste = gain_match * w_unit + (w_q - gain_match * w_unit).detach()
        else:
            w_ste = w_unit + (w_q - w_unit).detach()

        if self.training:
            with torch.no_grad():
                x2 = x.detach().pow(2).reshape(-1, self.in_f).mean(dim=0)
                self.act_sq_ema.mul_(0.95).add_(x2, alpha=0.05)

        return F.linear(x, w_ste * g_scale)


def apply_rope(x: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor) -> torch.Tensor:
    T = x.shape[2]
    c = cos_cache[:, :, :T, :]
    s = sin_cache[:, :, :T, :]
    xe, xo = x[..., 0::2], x[..., 1::2]
    return torch.stack((xe * c - xo * s, xe * s + xo * c), dim=-1).flatten(-2)


class AblationHoneLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 512,
        d_model: int = 64,
        max_seq_len: int = 32,
        n_layers: int = 2,
        k_steps: int = 2,
        d_ff: int = 128,
        mem_slots: int = 256,
        core_quant: str = "ternary_hone0",
        mem_quant: str = "ternary_hone0",
        unlock_out_gain: bool = False,
        tangent_ste: bool = False,
        canonicalize_post_rope_k: bool = False,
        is_dense_baseline: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = 4
        self.head_dim = d_model // 4
        self.k_steps = 1 if is_dense_baseline else k_steps
        self.is_dense_baseline = is_dense_baseline
        self.canonicalize_post_rope_k = canonicalize_post_rope_k

        t = torch.arange(max_seq_len, dtype=torch.float32)
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        ang = torch.outer(t, inv_f).view(1, 1, max_seq_len, self.head_dim // 2)
        self.register_buffer("cos_cache", ang.cos())
        self.register_buffer("sin_cache", ang.sin())

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)

        if is_dense_baseline:
            self.in_norm: nn.Module = nn.Identity()
            self.out_norm = SphereNorm(d_model, learnable_gain=True, init_gain=3.2)
            q_mode = "fp32"
        else:
            self.in_norm = SphereNorm(d_model, learnable_gain=False)
            # Initial logit std of unit-RMS h dot N(0, 0.02^2) tied emb at d=64 is 0.02*8 = 0.16!
            # Unlocking output gain initializes near 1 / (0.02 * sqrt(d)) * 0.55 ~ 3.44 and trains freely.
            init_g = (0.55 / (0.02 * math.sqrt(float(d_model)))) if unlock_out_gain else 1.0
            self.out_norm = SphereNorm(d_model, learnable_gain=unlock_out_gain, init_gain=init_g)
            q_mode = core_quant

        res_scale = 1.0 / math.sqrt(2.0 * float(n_layers * self.k_steps))
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict({
                "n1": SphereNorm(d_model, learnable_gain=is_dense_baseline),
                "wq": GaugeQuantSphereLinear(d_model, d_model, q_mode, tangent_ste),
                "wk": GaugeQuantSphereLinear(d_model, d_model, q_mode, tangent_ste),
                "wv": GaugeQuantSphereLinear(d_model, d_model, q_mode, tangent_ste),
                "wo": GaugeQuantSphereLinear(d_model, d_model, q_mode, tangent_ste, init_scale=res_scale),
                "n2": SphereNorm(d_model, learnable_gain=is_dense_baseline),
                "wg": GaugeQuantSphereLinear(d_model, d_ff, q_mode, tangent_ste),
                "wu": GaugeQuantSphereLinear(d_model, d_ff, q_mode, tangent_ste),
                "wd": GaugeQuantSphereLinear(d_ff, d_model, q_mode, tangent_ste, init_scale=res_scale),
            }))

        self.k_bias = nn.Parameter(torch.zeros(self.n_heads, self.head_dim)) if not is_dense_baseline else None
        self.step_gates = nn.Parameter(torch.full((self.k_steps,), 0.6))

        self.mem_slots = 0 if is_dense_baseline else mem_slots
        if self.mem_slots > 0:
            self.mem_keys = nn.Parameter(F.normalize(torch.randn(self.mem_slots, d_model), dim=-1))
            self.mem_vals = GaugeQuantSphereLinear(self.mem_slots, d_model, mem_quant, tangent_ste, init_scale=0.15)
            self.route_logits = nn.Parameter(torch.tensor([1.5, -1.5]))  # reflects Scale-2 core-dominant routing

    def core_and_mem_bytes(self) -> int:
        total = 0
        for name, mod in self.named_modules():
            if isinstance(mod, GaugeQuantSphereLinear):
                total += mod.quantized_bytes()
        if self.out_norm.gain.requires_grad and not self.is_dense_baseline:
            total += self.d_model * 4
        return total

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        x = self.in_norm(self.tok_emb(ids))
        for k in range(self.k_steps):
            h = x
            for blk in self.blocks:
                hn = blk["n1"](h)
                q = apply_rope(blk["wq"](hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2), self.cos_cache, self.sin_cache)
                ks = blk["wk"](hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                kr = apply_rope(ks, self.cos_cache, self.sin_cache)
                if self.k_bias is not None:
                    kb = self.k_bias.view(1, self.n_heads, 1, self.head_dim).expand(1, self.n_heads, T, self.head_dim)
                    kb_rot = apply_rope(kb, self.cos_cache, self.sin_cache)
                    if self.canonicalize_post_rope_k:
                        kb_rot = kb_rot - kb_rot.mean(dim=2, keepdim=True)
                    kr = kr + kb_rot
                v = blk["wv"](hn).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
                ao = F.scaled_dot_product_attention(q, kr, v, is_causal=True).transpose(1, 2).reshape(B, T, self.d_model)
                h = h + blk["wo"](ao)
                fn = blk["n2"](h)
                h = h + blk["wd"](F.silu(blk["wg"](fn)) * blk["wu"](fn))
            core_delta = h - x
            if self.mem_slots > 0:
                rw = F.softmax(self.route_logits, dim=0) * 2.0
                scores = F.normalize(h, dim=-1) @ F.normalize(self.mem_keys, dim=-1).t()
                topv, topi = scores.topk(4, dim=-1)
                sw = torch.zeros(B, T, self.mem_slots, device=x.device)
                sw.scatter_(-1, topi, F.softmax(topv * 8.0, dim=-1))
                mem_delta = self.mem_vals(sw)
                x = x + F.softplus(self.step_gates[k]) * (rw[0] * core_delta + rw[1] * mem_delta)
            else:
                x = h
        out_h = self.out_norm(x)
        return F.linear(out_h, self.tok_emb.weight)


def compute_lm_loss(logits: torch.Tensor, targets: torch.Tensor, surprise_alpha: float) -> torch.Tensor:
    B, T, V = logits.shape
    tok_nll = F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1), reduction="none").view(B, T)
    if surprise_alpha <= 0.0:
        return tok_nll.mean()
    with torch.no_grad():
        probs = F.softmax(logits.detach(), dim=-1)
        p_true = probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        p_err = 1.0 - p_true
        p_bar = p_err.mean(dim=-1, keepdim=True)
        w = (1.0 + surprise_alpha * (p_err - p_bar)).clamp_min(0.1)
        w = w / w.mean(dim=-1, keepdim=True).clamp_min(1e-8)
    return (w * tok_nll).mean()


@torch.no_grad()
def evaluate_unweighted_ppl(model: nn.Module, val_seqs: torch.Tensor) -> Tuple[float, float]:
    model.eval()
    x = val_seqs[:, :-1]
    y = val_seqs[:, 1:]
    logits = model(x)
    ce = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item())
    return ce, math.exp(ce)


def train_and_eval_arm(
    arm_cfg: Dict[str, Any],
    seed: int,
    train_seqs: torch.Tensor,
    val_seqs: torch.Tensor,
    steps: int,
    batch_size: int = 32,
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    model = AblationHoneLM(**arm_cfg["model_kwargs"])
    # Match Hone-0 Scale-2 AdamW setup (weight_decay=0.1 on matrix/embedding weights, 0.0 on 1D gains/scales)
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.1},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=3.5e-3,
    )
    gen = torch.Generator()
    gen.manual_seed(seed + 1000)
    n_tr = train_seqs.shape[0]

    model.train()
    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,), generator=gen)
        batch = train_seqs[idx]
        opt.zero_grad()
        logits = model(batch[:, :-1])
        loss = compute_lm_loss(logits, batch[:, 1:], surprise_alpha=arm_cfg["surprise_alpha"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if step == int(steps * 0.7):
            for pg in opt.param_groups:
                pg["lr"] = 1.2e-3
        opt.step()

    ce, ppl = evaluate_unweighted_ppl(model, val_seqs)
    return {
        "seed": seed,
        "val_ce": ce,
        "val_ppl": ppl,
        "core_and_mem_bytes": model.core_and_mem_bytes(),
    }


def run_ablation(steps: int = 160, seeds: Tuple[int, ...] = (42, 137, 2026)) -> Dict[str, Any]:
    torch.set_num_threads(2)
    repo_root = Path(__file__).resolve().parents[2]
    train_seqs, val_seqs, corpus_meta = load_in_repo_lm_dataset(repo_root, seq_len=32)
    h5_surrogate = illustrate_h5_surrogate_fixed_point(alpha=1.0)

    arms: List[Dict[str, Any]] = [
        {
            "id": "1_dense_bf16_matched_baseline",
            "surprise_alpha": 0.0,
            "model_kwargs": {
                "n_layers": 4, "k_steps": 1, "d_ff": 160, "mem_slots": 0,
                "is_dense_baseline": True,
            },
        },
        {
            "id": "2_hone0_current_1p67bpw",
            "surprise_alpha": 1.0,
            "model_kwargs": {
                "n_layers": 2, "k_steps": 2, "d_ff": 128, "mem_slots": 1280,
                "core_quant": "ternary_hone0", "mem_quant": "ternary_hone0",
                "unlock_out_gain": False, "tangent_ste": False, "canonicalize_post_rope_k": False,
            },
        },
        {
            "id": "3_hone0_plus_M1_out_gain",
            "surprise_alpha": 1.0,
            "model_kwargs": {
                "n_layers": 2, "k_steps": 2, "d_ff": 128, "mem_slots": 1280,
                "core_quant": "ternary_hone0", "mem_quant": "ternary_hone0",
                "unlock_out_gain": True, "tangent_ste": False, "canonicalize_post_rope_k": False,
            },
        },
        {
            "id": "4_hone0_plus_M1_M2_proper_ce",
            "surprise_alpha": 0.0,
            "model_kwargs": {
                "n_layers": 2, "k_steps": 2, "d_ff": 128, "mem_slots": 1280,
                "core_quant": "ternary_hone0", "mem_quant": "ternary_hone0",
                "unlock_out_gain": True, "tangent_ste": False, "canonicalize_post_rope_k": False,
            },
        },
        {
            "id": "5_hone0_v2_2bpw_core_fullmem",
            "surprise_alpha": 0.0,
            "model_kwargs": {
                "n_layers": 2, "k_steps": 2, "d_ff": 128, "mem_slots": 1280,
                "core_quant": "cell600_2bpw", "mem_quant": "ternary_hone0",
                "unlock_out_gain": True, "tangent_ste": True, "canonicalize_post_rope_k": True,
            },
        },
        {
            "id": "6_hone0_v2_isobyte_reallocated",
            "surprise_alpha": 0.0,
            "model_kwargs": {
                "n_layers": 2, "k_steps": 2, "d_ff": 128, "mem_slots": 640,
                "core_quant": "cell600_2bpw", "mem_quant": "ternary_hone0",
                "unlock_out_gain": True, "tangent_ste": True, "canonicalize_post_rope_k": True,
            },
        },
    ]

    summary: Dict[str, Any] = {}
    for arm in arms:
        per_seed = [train_and_eval_arm(arm, s, train_seqs, val_seqs, steps=steps) for s in seeds]
        ppls = [r["val_ppl"] for r in per_seed]
        ces = [r["val_ce"] for r in per_seed]
        q_bytes = per_seed[0]["core_and_mem_bytes"]
        summary[arm["id"]] = {
            "core_and_mem_bytes": q_bytes,
            "mean_val_ce": round(float(np.mean(ces)), 5),
            "mean_val_ppl": round(float(np.mean(ppls)), 4),
            "std_val_ppl": round(float(np.std(ppls)), 4),
            "per_seed_ppl": {str(r["seed"]): round(r["val_ppl"], 4) for r in per_seed},
        }

    b_hone0 = summary["2_hone0_current_1p67bpw"]["core_and_mem_bytes"]
    b_iso = summary["6_hone0_v2_isobyte_reallocated"]["core_and_mem_bytes"]
    require(b_iso <= b_hone0, f"Iso-byte Hone-0 v2 ({b_iso} B) must not exceed Hone-0 ({b_hone0} B)")

    ppl_base = summary["1_dense_bf16_matched_baseline"]["mean_val_ppl"]
    ppl_hone0 = summary["2_hone0_current_1p67bpw"]["mean_val_ppl"]
    ppl_iso = summary["6_hone0_v2_isobyte_reallocated"]["mean_val_ppl"]
    ppl_2bpw = summary["5_hone0_v2_2bpw_core_fullmem"]["mean_val_ppl"]

    require(ppl_hone0 > ppl_base, "Dense baseline must outperform locked Hone-0 on high-rank LM")
    require(ppl_iso < ppl_hone0, "Iso-byte Hone-0 v2 must beat Hone-0 at <= bytes")

    gap_hone0 = ppl_hone0 - ppl_base
    iso_closure_pct = ((ppl_hone0 - ppl_iso) / gap_hone0) * 100.0
    full2b_closure_pct = ((ppl_hone0 - ppl_2bpw) / gap_hone0) * 100.0
    require(iso_closure_pct >= 40.0, f"Iso-byte Hone-0 v2 gap closure {iso_closure_pct:.2f}% missed 40% gate")

    preregistered_scale2_spec = {
        "target_scale": "Scale-2 (~131M total params, d_model=1024, 6 shared blocks x k_target=2.0)",
        "seeds": [42, 137, 2026],
        "tokens_per_seed": 117964800,
        "steps_per_seed": 1800,
        "batch_tokens_per_step": 65536,
        "evaluation_corpora": ["WikiText-103-raw-v1-validation", "FineWeb-Edu-heldout-validation"],
        "arms": {
            "control_dense_bf16": "12-layer BaselineTransformer (258.5 MiB BF16, tuned cosine LR & weight decay)",
            "null_hone0_current": "Hone-0 Scale-2 ternary (24,978,368 B = 23.821 MiB core, alpha=1.0, locked out_norm)",
            "remedy_A_hone0_v2_isobyte_l3": (
                "S=180 (M=32,400 ternary memory slots) + 2.00-bpw 600-cell+8 shape-gain on all 61,997,056 "
                "core+Woodbury weights + learnable per-channel out_norm gain + proper CE (alpha=0.0 on LM) "
                "+ tangent-scale STE + centered post-RoPE k_bias = 21,966,976 B (20.949 MiB < 23.821 MiB < 24 MiB L3)"
            ),
            "remedy_B_hone0_v2_full_2bpw": (
                "Full M=65,536 memory + 2.00-bpw 600-cell+8 / E8-Ball-65536 across all 122,159,104 weights "
                "(unpadded 31,018,752 B = 29.582 MiB core; 35,485,584 B = 33.842 MiB w/ 4-bit emb)"
            ),
        },
        "kill_gate": (
            "FALSIFIED if 3-seed mean held-out perplexity gap closure "
            "(PPL_Hone0 - PPL_Hone0_v2_isobyte) / (PPL_Hone0 - PPL_BF16) < 40.0% on either WikiText-103 "
            "or FineWeb-Edu, OR if Suite-B exact-sequence reasoning accuracy regresses > 1.0 percentage point."
        ),
    }

    payload = {
        "status": "PASS",
        "steps_per_seed": steps,
        "seeds": list(seeds),
        "corpus": corpus_meta,
        "h5_surrogate_illustration_and_single_target_identity": h5_surrogate,
        "arms": summary,
        "gap_diagnosis_and_closure": {
            "hone0_vs_dense_bf16_ppl_inflation_pct": round((ppl_hone0 / ppl_base - 1.0) * 100.0, 2),
            "hone0_v2_isobyte_vs_hone0_byte_delta": b_iso - b_hone0,
            "hone0_v2_isobyte_gap_closure_pct": round(iso_closure_pct, 2),
            "hone0_v2_full2bpw_gap_closure_pct": round(full2b_closure_pct, 2),
        },
        "preregistered_scale2_falsification_spec": preregistered_scale2_spec,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["certificate_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="3-seed CPU root-cause diagnosis & iso-byte Hone-0 v2 ablation.")
    ap.add_argument("--steps", type=int, default=160, help="Training steps per seed (default: 160)")
    ap.add_argument("--fast-selfcheck", action="store_true", help="Fast 12-step 1-seed deterministic R4 self-check")
    ap.add_argument("--write-json", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    if args.fast_selfcheck:
        res = run_ablation(steps=24, seeds=(42,))
    else:
        res = run_ablation(steps=args.steps, seeds=(42, 137, 2026))
    txt = json.dumps(res, indent=2, sort_keys=True)
    print(txt)
    if args.write_json:
        p = Path(args.write_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
