"""H3 & H4: Adaptive-Depth Iterative Refinement Operator T_theta + Continuous Latent State.

Implements:
- StepPhaseConditioner:
    Lightweight sinusoidal step harmonic basis + learnable rank-r phase modulation
    (alpha_k, beta_k, gate_k) across refinement iterations k = 1..K_max.
- RefinementBlock:
    Shared GQA causal self-attention (RoPE + 0-bpw KeyBiasGauge + GaugeQuantLinear)
    + SwiGLU FFN (or optional sparse routed top-k micro-experts).
- IterativeRefinementCore:
    Iterates T_theta over continuous latent representations x_0 -> x_1 -> ... -> x_K
    BEFORE discrete vocabulary projection:
      - Computes relative residual step norm r_k = ||x_k - x_{k-1}||_2 / (||x_{k-1}||_2 + eps).
      - Differentiable ACT/residual halting gate h_k = sigmoid(w_h^T x_hat_k + c_r log(r_k + eps) + b_k)
        producing exact halting distribution p_k (sum_k p_k = 1) and expected depth K_bar.
      - Inference-time early exit when cumulative halting mass >= 1 - halt_eps or r_k < thresh.
      - Matched fixed-depth uniform null (adaptive_depth=False) using IDENTICAL parameters
        at uniform depth K_fixed.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .butterfly import ButterflyOrthogonalLinear
from .config import HoneConfig
from .gauge import KeyBiasGauge, RotaryCache, apply_rope, make_norm
from .memory import DecoupledAssociativeMemory, MatchedDenseFFNNull, WoodburyCausalContextLayer
from .quant_sram import GaugeQuantLinear


def _make_core_linear(
    cfg: HoneConfig,
    in_features: int,
    out_features: int,
    init_scale: float = 1.0,
) -> nn.Module:
    if cfg.use_butterfly_linear:
        return ButterflyOrthogonalLinear(
            in_features,
            out_features,
            n_stacks=cfg.butterfly_stacks,
            bias=False,
            learnable_scale=True,
            init_scale=init_scale,
            eps=cfg.gauge_eps,
        )
    spec_bound = 0.0
    if cfg.contractive_implicit and cfg.contractive_spectral_norm and cfg.contractive_spec_bound > 0.0:
        # Preserve aspect-ratio scaling for rectangular FFN expansions while capping spectral norm
        aspect = math.sqrt(max(1.0, float(out_features) / float(max(1, in_features))))
        spec_bound = float(cfg.contractive_spec_bound) * aspect
    return GaugeQuantLinear(
        in_features,
        out_features,
        bias=False,
        gauge_mode=cfg.gauge_mode,
        quant_mode=cfg.quant_mode,
        use_wishart_quant=cfg.use_wishart_quant,
        wishart_a_rel=cfg.quant_wishart_a_rel,
        ema_decay=cfg.quant_ema_decay,
        init_scale=init_scale,
        eps=cfg.gauge_eps,
        spectral_bound=spec_bound,
    )


# --------------------------------------------------------------------------- #
# H13: Exact Alternating Proximal Constraint Projectors Pi_C(T_theta(x_k))    #
# --------------------------------------------------------------------------- #

def project_linear_conservation(
    x: torch.Tensor,
    a_mat: torch.Tensor,
    b_vec: torch.Tensor,
) -> torch.Tensor:
    """Exact Euclidean projection onto affine conservation manifold {x : A x = b}:
        Pi(x) = x - A^T (A A^T)^{-1} (A x - b)
    Satisfies exact feasibility ||A Pi(x) - b|| = 0 and idempotence Pi(Pi(x)) = Pi(x).
    """
    orig_dtype = x.dtype
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    xf = x.to(work_dtype)
    af = a_mat.to(device=x.device, dtype=work_dtype)  # [m, d]
    bf = b_vec.to(device=x.device, dtype=work_dtype)  # [m]
    aat = torch.matmul(af, af.t())                    # [m, m]
    # Residual r = A x - b: [..., m]
    resid = torch.matmul(xf, af.t()) - bf
    # Solve (A A^T) u^T = r^T
    u = torch.linalg.solve(aat, resid.reshape(-1, af.shape[0]).t()).t().reshape(*xf.shape[:-1], af.shape[0])
    proj = xf - torch.matmul(u, af)
    return proj.to(orig_dtype)


class ProximalConstraintProjector(nn.Module):
    """H13: Exact idempotent alternating proximal projection Pi_C inside continuous latent loop."""

    def __init__(self, d_model: int, constraint: str = "typed_sphere", n_groups: int = 4, eps: float = 1e-8) -> None:
        super().__init__()
        self.d_model = d_model
        self.constraint = constraint
        self.n_groups = max(1, n_groups)
        if constraint == "typed_sphere" and d_model % self.n_groups != 0:
            # Fall back cleanly to largest divisor <= n_groups
            for g in range(self.n_groups, 0, -1):
                if d_model % g == 0:
                    self.n_groups = g
                    break
        self.eps = eps

    def violation(self, x: torch.Tensor) -> torch.Tensor:
        """Measure exact constraint residual ||x - Pi_C(x)||_2 / (||x||_2 + eps)."""
        xf = x.float()
        px = self.forward(xf).float()
        num = torch.linalg.vector_norm(xf - px, dim=-1)
        den = torch.linalg.vector_norm(xf, dim=-1).clamp_min(1e-6)
        return (num / den).mean()

    def forward(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        del step_idx
        orig_dtype = x.dtype
        xf = x if orig_dtype == torch.float64 else x.float()
        D = xf.shape[-1]

        if self.constraint == "sphere_radius":
            rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf / rms).to(orig_dtype)

        if self.constraint == "conservation_zero_sum":
            # Exact orthogonal projection onto {1^T x = 0} intersected with S^{D-1}(sqrt(D))
            centered = xf - xf.mean(dim=-1, keepdim=True)
            rms = torch.sqrt(centered.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (centered / rms).to(orig_dtype)

        if self.constraint == "typed_sphere":
            # Exact per-register sphere conservation: each of G typed latent slots has exact rms = 1.0
            G = self.n_groups
            dg = D // G
            xg = xf.view(*xf.shape[:-1], G, dg)
            rms = torch.sqrt(xg.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xg / rms).reshape(*xf.shape[:-1], D).to(orig_dtype)

        raise ValueError(f"Unknown proximal constraint: {self.constraint}")


class StepPhaseConditioner(nn.Module):
    """Sinusoidal + learnable low-rank step conditioning for iteration k in 1..K_max."""

    def __init__(self, d_model: int, k_max: int, rank: int = 2, init_res_gate: float = 0.5) -> None:
        super().__init__()
        self.d_model = d_model
        self.k_max = k_max
        self.rank = max(1, rank)

        # Exact sinusoidal harmonic basis over step index k = 0..k_max-1
        pos = torch.arange(k_max, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / max(d_model, 2)))
        emb = torch.zeros(k_max, d_model, dtype=torch.float32)
        emb[:, 0::2] = torch.sin(pos * div)
        emb[:, 1::2] = torch.cos(pos * div[: emb[:, 1::2].shape[1]])
        self.register_buffer("sin_emb", emb, persistent=False)

        # Rank-r FiLM scale/shift + residual gate per step (<0.3% param overhead)
        self.step_u = nn.Parameter(torch.randn(k_max, self.rank) * 0.05)
        self.v_scale = nn.Parameter(torch.zeros(self.rank, d_model))
        self.v_shift = nn.Parameter(torch.zeros(self.rank, d_model))
        self.sin_gain = nn.Parameter(torch.tensor(0.05, dtype=torch.float32))
        self.res_gates = nn.Parameter(torch.full((k_max,), float(init_res_gate), dtype=torch.float32))

    def modulate(self, x: torch.Tensor, step_idx: int) -> torch.Tensor:
        orig_dtype = x.dtype
        u = self.step_u[step_idx]  # [rank]
        scale = 1.0 + torch.matmul(u, self.v_scale)
        shift = torch.matmul(u, self.v_shift) + self.sin_gain * self.sin_emb[step_idx]
        out = x.float() * scale.view(1, 1, -1) + shift.view(1, 1, -1)
        return out.to(orig_dtype)

    def residual_gate(self, step_idx: int) -> torch.Tensor:
        return F.softplus(self.res_gates[step_idx])


class HoneAttention(nn.Module):
    """Causal GQA self-attention with H2 GaugeQuantLinear, RoPE, and 0-bpw KeyBiasGauge."""

    def __init__(self, cfg: HoneConfig, init_out_scale: float = 1.0) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads

        self.wq = _make_core_linear(cfg, cfg.d_model, cfg.n_heads * cfg.head_dim)
        self.wk = _make_core_linear(cfg, cfg.d_model, cfg.n_kv_heads * cfg.head_dim)
        self.wv = _make_core_linear(cfg, cfg.d_model, cfg.n_kv_heads * cfg.head_dim)
        self.wo = _make_core_linear(cfg, cfg.n_heads * cfg.head_dim, cfg.d_model, init_scale=init_out_scale)
        self.key_bias_gauge = KeyBiasGauge(cfg.n_kv_heads, cfg.head_dim, enabled=cfg.use_key_bias_gauge)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = self.key_bias_gauge.rotate_and_add_bias(k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.wo(out)


class HoneSwiGLU(nn.Module):
    """SwiGLU FFN with H2+H6 GaugeQuantLinear (or optional sparse routed micro-experts)."""

    def __init__(self, cfg: HoneConfig, init_out_scale: float = 1.0) -> None:
        super().__init__()
        self.use_sparse = cfg.use_sparse_experts and cfg.n_experts > 1
        self.n_experts = cfg.n_experts if self.use_sparse else 1
        self.top_k = min(cfg.top_k_experts, self.n_experts)

        if not self.use_sparse:
            self.w_gate = _make_core_linear(cfg, cfg.d_model, cfg.d_ff)
            self.w_up = _make_core_linear(cfg, cfg.d_model, cfg.d_ff)
            self.w_down = _make_core_linear(cfg, cfg.d_ff, cfg.d_model, init_scale=init_out_scale)
        else:
            d_exp = max(16, cfg.d_ff // self.top_k)
            self.router = nn.Linear(cfg.d_model, self.n_experts, bias=False)
            self.experts = nn.ModuleList([
                nn.ModuleDict({
                    "gate": _make_core_linear(cfg, cfg.d_model, d_exp),
                    "up": _make_core_linear(cfg, cfg.d_model, d_exp),
                    "down": _make_core_linear(cfg, d_exp, cfg.d_model, init_scale=init_out_scale),
                })
                for _ in range(self.n_experts)
            ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_sparse:
            return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        logits = self.router(x)
        top_vals, top_idx = torch.topk(logits, k=self.top_k, dim=-1)
        probs = F.softmax(top_vals.float(), dim=-1).to(x.dtype)
        out = torch.zeros_like(x)
        for k_pos in range(self.top_k):
            idx_k = top_idx[..., k_pos]
            w_k = probs[..., k_pos].unsqueeze(-1)
            for e_id, exp in enumerate(self.experts):
                mask = (idx_k == e_id)
                if mask.any():
                    xe = x[mask]
                    ye = exp["down"](F.silu(exp["gate"](xe)) * exp["up"](xe))
                    out[mask] = out[mask] + w_k[mask] * ye
        return out


class RefinementBlock(nn.Module):
    """Single shared layer inside the iterative refinement operator T_theta."""

    def __init__(self, cfg: HoneConfig) -> None:
        super().__init__()
        eff_depth = max(1, cfg.n_core_layers if cfg.contractive_implicit else cfg.n_core_layers * cfg.k_fixed)
        init_out_scale = 1.0 / math.sqrt(2.0 * float(eff_depth))
        self.norm1 = make_norm(
            cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps,
            learnable_scale=cfg.sphere_learnable_scale,
        )
        self.attn = HoneAttention(cfg, init_out_scale=init_out_scale)
        self.norm2 = make_norm(
            cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps,
            learnable_scale=cfg.sphere_learnable_scale,
        )
        self.ffn = HoneSwiGLU(cfg, init_out_scale=init_out_scale)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.ffn(self.norm2(x))
        return x


class IterativeRefinementCore(nn.Module):
    """Adaptive-depth continuous latent refinement core T_theta (H3 & H4) + optional H1 memory.

    In adaptive_depth=True mode:
        Iterates k = 1..K_max in continuous latent space, computing relative residual step
        norms r_k = ||x_k - x_{k-1}||_2 / (||x_{k-1}||_2 + eps) and differentiable ACT
        halting probabilities p_k = P(halt at step k).
        Outputs x_out = sum_k p_k * x_k (training) or exact early-exited token states (eval).

    In adaptive_depth=False mode (matched fixed-depth null):
        Runs the EXACT same shared operator for uniform depth k = 1..K_fixed for all tokens.
    """

    def __init__(self, cfg: HoneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.k_max = cfg.k_max
        self.k_fixed = cfg.k_fixed
        self.adaptive_depth = cfg.adaptive_depth
        self.halt_eps = cfg.halt_eps
        self.residual_halt_thresh = cfg.residual_halt_thresh

        self.rope = RotaryCache(cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.step_cond = StepPhaseConditioner(
            cfg.d_model, cfg.k_max, rank=cfg.step_cond_rank,
            init_res_gate=1.0 / math.sqrt(float(max(1, cfg.k_fixed))),
        )
        self.blocks = nn.ModuleList([RefinementBlock(cfg) for _ in range(cfg.n_core_layers)])

        # H1 Decoupled Associative Memory OR exact iso-parameter Dense-FFN null
        if cfg.use_decoupled_memory:
            self.memory: Optional[nn.Module] = DecoupledAssociativeMemory(
                d_model=cfg.d_model,
                n_subkeys=cfg.memory_subkeys,
                key_dim=cfg.memory_key_dim,
                val_dim=cfg.memory_val_dim,
                n_heads=cfg.memory_heads,
                top_k=cfg.memory_top_k,
                sub_top_k=cfg.memory_sub_top_k,
                temperature=cfg.memory_temperature,
                gauge_mode=cfg.gauge_mode,
                use_sphere_norm=cfg.use_sphere_norm,
                quant_mode=cfg.quant_mode,
                use_wishart_quant=cfg.use_wishart_quant,
                wishart_a_rel=cfg.quant_wishart_a_rel,
                quantize_values=cfg.quantize_memory_values,
                eps=cfg.gauge_eps,
            )
        elif cfg.use_dense_ffn_null:
            # Compute exact parameter count of the corresponding DecoupledAssociativeMemory
            probe_mem = DecoupledAssociativeMemory(
                d_model=cfg.d_model,
                n_subkeys=cfg.memory_subkeys,
                key_dim=cfg.memory_key_dim,
                val_dim=cfg.memory_val_dim,
                n_heads=cfg.memory_heads,
                top_k=cfg.memory_top_k,
                sub_top_k=cfg.memory_sub_top_k,
                gauge_mode=cfg.gauge_mode,
                use_sphere_norm=cfg.use_sphere_norm,
                eps=cfg.gauge_eps,
            )
            mem_params = sum(p.numel() for p in probe_mem.parameters())
            del probe_mem
            self.memory = MatchedDenseFFNNull(
                d_model=cfg.d_model,
                target_params=mem_params,
                gauge_mode=cfg.gauge_mode,
                use_sphere_norm=cfg.use_sphere_norm,
                eps=cfg.gauge_eps,
            )
        else:
            self.memory = None

        # H8: Optional Closed-Form Rank-r Woodbury Causal Context Compiler
        if cfg.use_woodbury_context:
            self.woodbury_ctx: Optional[WoodburyCausalContextLayer] = WoodburyCausalContextLayer(
                d_model=cfg.d_model,
                key_dim=cfg.woodbury_key_dim,
                ridge=cfg.woodbury_ridge,
                rank=cfg.woodbury_rank,
                gauge_mode=cfg.gauge_mode,
                use_sphere_norm=cfg.use_sphere_norm,
                quant_mode=cfg.quant_mode,
                use_wishart_quant=cfg.use_wishart_quant,
                wishart_a_rel=cfg.quant_wishart_a_rel,
                eps=cfg.gauge_eps,
            )
        else:
            self.woodbury_ctx = None

        # H11: Hybrid Cayley-Butterfly orthogonal step mixer (norm-preserving multi-hop braid)
        if cfg.use_butterfly_step_mixer:
            self.butterfly_mixer: Optional[ButterflyOrthogonalLinear] = ButterflyOrthogonalLinear(
                cfg.d_model,
                cfg.d_model,
                n_stacks=cfg.butterfly_mixer_stacks,
                bias=False,
                learnable_scale=False,
                init_scale=1.0,
                eps=cfg.gauge_eps,
            )
            self.butterfly_mix_gate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        else:
            self.butterfly_mixer = None
            self.register_parameter("butterfly_mix_gate", None)

        # H11: Vectorized hierarchical pathway router (balances core / H1 memory / H8 woodbury per token)
        if cfg.use_hierarchical_routing:
            self.path_router_norm = make_norm(cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps)
            self.path_router = nn.Linear(cfg.d_model, 3, bias=True)
            nn.init.zeros_(self.path_router.weight)
            nn.init.zeros_(self.path_router.bias)
            self.path_step_bias = nn.Parameter(torch.zeros((cfg.k_max, 3), dtype=torch.float32))
        else:
            self.path_router_norm = None
            self.path_router = None
            self.register_parameter("path_step_bias", None)

        # H12: Delta-sparse residual propagation settings
        self.delta_sparse_mode = cfg.delta_sparse_mode
        self.delta_sparse_eps = float(cfg.delta_sparse_eps)
        self.delta_sparse_random_null = bool(cfg.delta_sparse_random_null)

        # H13: Alternating proximal constraint projection Pi_C(T_theta(x_k))
        if cfg.use_proximal_projection:
            self.prox_proj: Optional[ProximalConstraintProjector] = ProximalConstraintProjector(
                d_model=cfg.d_model,
                constraint=cfg.proximal_constraint,
                n_groups=cfg.proximal_groups,
                eps=cfg.gauge_eps,
            )
        else:
            self.prox_proj = None

        # H14a: O(1)-memory implicit fixed-point / phantom-gradient adjoint
        self.implicit_adjoint = cfg.implicit_adjoint
        self.phantom_grad_steps = max(1, int(cfg.phantom_grad_steps))
        # H14a-Contractive: Law-2 steelman Banach input-injected contractive fixed point
        self.contractive_implicit = cfg.contractive_implicit
        self.contractive_gamma = float(cfg.contractive_gamma)
        self.contractive_damping = float(cfg.contractive_damping)
        self.contractive_unrolled = bool(cfg.contractive_unrolled)
        if self.contractive_implicit:
            self.contractive_out_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        else:
            self.register_parameter("contractive_out_scale", None)

        # H4: Learned differentiable halting gate combining latent state + centered log residual norm
        self.halt_norm = make_norm(cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps)
        self.halt_proj = nn.Linear(cfg.d_model, 1, bias=False)
        self.halt_res_coeff = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
        # Initialize bias so expected initial depth is centered cleanly near k_target
        init_p = min(0.85, max(0.10, 1.0 / float(max(1.0, cfg.k_target))))
        init_bias = math.log(init_p / (1.0 - init_p))
        self.halt_step_bias = nn.Parameter(torch.full((cfg.k_max,), init_bias, dtype=torch.float32))
        nn.init.zeros_(self.halt_proj.weight)

    def _apply_step(
        self,
        x_prev: torch.Tensor,
        step_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        constraint_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h_in = self.step_cond.modulate(x_prev, step_idx)
        # H11: Optional norm-preserving orthogonal Butterfly step mixer (Q^T Q = I)
        if self.butterfly_mixer is not None and self.butterfly_mix_gate is not None:
            mix_g = torch.sigmoid(self.butterfly_mix_gate).to(h_in.dtype) * 0.25
            h_in = (1.0 - mix_g) * h_in + mix_g * self.butterfly_mixer(h_in)

        h_core = h_in
        for blk in self.blocks:
            h_core = blk(h_core, cos, sin)
        core_delta = h_core - h_in

        step_aux: Dict[str, torch.Tensor] = {}
        if self.path_router is not None and self.path_router_norm is not None:
            r_logits = self.path_router(self.path_router_norm(h_core)).float() + self.path_step_bias[step_idx].float()
            r_weights = F.softmax(r_logits, dim=-1) * 3.0  # Starts at exact [1.0, 1.0, 1.0]
            w_core = r_weights[..., 0:1].to(h_in.dtype)
            w_mem = r_weights[..., 1:2].to(h_in.dtype)
            w_wb = r_weights[..., 2:3].to(h_in.dtype)
            with torch.no_grad():
                step_aux["route_core_w"] = (r_weights[..., 0] / 3.0).mean()
                step_aux["route_mem_w"] = (r_weights[..., 1] / 3.0).mean()
                step_aux["route_wb_w"] = (r_weights[..., 2] / 3.0).mean()
            h = h_in + w_core * core_delta
            if self.memory is not None:
                m_delta, mem_aux = self.memory(h_core)
                h = h + w_mem * m_delta
                step_aux.update(mem_aux)
            if self.woodbury_ctx is not None:
                w_delta, wb_aux = self.woodbury_ctx(h_core)
                h = h + w_wb * w_delta
                step_aux.update(wb_aux)
        else:
            h = h_core
            if self.memory is not None:
                m_delta, mem_aux = self.memory(h)
                h = h + m_delta
                step_aux.update(mem_aux)
            if self.woodbury_ctx is not None:
                w_delta, wb_aux = self.woodbury_ctx(h)
                h = h + w_delta
                step_aux.update(wb_aux)

        gate = self.step_cond.residual_gate(step_idx).to(x_prev.dtype)
        delta = gate * (h - x_prev)

        # H12: Measure exact active coordinate fraction (scale-invariant vs token RMS)
        with torch.no_grad():
            rms_prev = torch.sqrt(x_prev.float().pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            thresh = self.delta_sparse_eps * rms_prev
            mag_mask = (delta.float().abs() > thresh)
            if self.delta_sparse_mode and self.delta_sparse_random_null:
                # Matched random coordinate-masking null: keep the exact per-token active count
                # k_active = mag_mask.sum(dim=-1) uniformly at random across feature coordinates.
                k_active = mag_mask.sum(dim=-1, keepdim=True)
                rand_scores = torch.rand(delta.shape, device=delta.device, dtype=torch.float32)
                ranks = rand_scores.argsort(dim=-1).argsort(dim=-1)
                active_mask = ranks < k_active
            else:
                active_mask = mag_mask
            active_frac = active_mask.float().mean()
        step_aux["delta_active_frac"] = active_frac

        if self.delta_sparse_mode:
            # STE sparse delta propagation: forward pass strictly zeroes sub-threshold coordinates
            delta_hard = delta * active_mask.to(delta.dtype)
            delta = delta + (delta_hard - delta).detach() if self.training else delta_hard

        x_next = x_prev + delta

        # H13: Exact alternating proximal constraint projection Pi_C(T_theta(x_k))
        proj = constraint_fn if constraint_fn is not None else self.prox_proj
        if proj is not None:
            with torch.no_grad():
                x_proj_chk = proj(x_next.detach(), step_idx)
                v_before = (
                    torch.linalg.vector_norm((x_next.detach() - x_proj_chk).float(), dim=-1)
                    / torch.linalg.vector_norm(x_next.detach().float(), dim=-1).clamp_min(1e-6)
                ).mean()
            x_next = proj(x_next, step_idx)
            with torch.no_grad():
                x_reproj = proj(x_next.detach(), step_idx)
                v_after = (
                    torch.linalg.vector_norm((x_next.detach() - x_reproj).float(), dim=-1)
                    / torch.linalg.vector_norm(x_next.detach().float(), dim=-1).clamp_min(1e-6)
                ).mean()
            step_aux["prox_violation_before"] = v_before
            step_aux["prox_violation_after"] = v_after

        return x_next, step_aux

    def _apply_contractive_step(
        self,
        z_prev: torch.Tensor,
        x0: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        constraint_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """H14a-Contractive step: T_theta(z; x_0) = R_theta(x_0 + gamma * z) with Banach damping.

        Explicitly injects x_0 at every iteration (preventing unigram collapse under contraction),
        contracts feedback z by gamma in (0.5, 0.85) so dT/dz = gamma * dR/du, and applies
        Krasnoselskii-Mann damping z_{k+1} = (1 - eta) * z_k + eta * T_theta(z_k; x_0).
        """
        u_in = x0 + self.contractive_gamma * z_prev
        h = u_in
        for blk in self.blocks:
            h = blk(h, cos, sin)
        step_aux: Dict[str, torch.Tensor] = {}
        if self.memory is not None:
            m_delta, mem_aux = self.memory(h)
            h = h + m_delta
            step_aux.update(mem_aux)
        if self.woodbury_ctx is not None:
            w_delta, wb_aux = self.woodbury_ctx(h)
            h = h + w_delta
            step_aux.update(wb_aux)

        t_val = h - u_in  # Pure step-invariant residual operator R_theta(x_0 + gamma * z_prev)
        eta = self.contractive_damping
        z_next = (1.0 - eta) * z_prev + eta * t_val
        delta = z_next - z_prev

        with torch.no_grad():
            rms_ref = torch.sqrt((x0 + z_prev).float().pow(2).mean(dim=-1, keepdim=True) + 1e-8)
            active_mask = (delta.float().abs() > (self.delta_sparse_eps * rms_ref))
            step_aux["delta_active_frac"] = active_mask.float().mean()

        if self.delta_sparse_mode:
            delta_hard = delta * active_mask.to(delta.dtype)
            delta = delta + (delta_hard - delta).detach() if self.training else delta_hard
            z_next = z_prev + delta

        proj = constraint_fn if constraint_fn is not None else self.prox_proj
        if proj is not None:
            x_cand = x0 + z_next
            with torch.no_grad():
                x_proj_chk = proj(x_cand.detach(), 0)
                v_before = (
                    torch.linalg.vector_norm((x_cand.detach() - x_proj_chk).float(), dim=-1)
                    / torch.linalg.vector_norm(x_cand.detach().float(), dim=-1).clamp_min(1e-6)
                ).mean()
            x_proj = proj(x_cand, 0)
            z_next = x_proj - x0
            with torch.no_grad():
                x_reproj = proj(x_proj.detach(), 0)
                v_after = (
                    torch.linalg.vector_norm((x_proj.detach() - x_reproj).float(), dim=-1)
                    / torch.linalg.vector_norm(x_proj.detach().float(), dim=-1).clamp_min(1e-6)
                ).mean()
            step_aux["prox_violation_before"] = v_before
            step_aux["prox_violation_after"] = v_after

        return z_next, step_aux

    def _forward_contractive(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        early_exit_eval: bool = False,
        constraint_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Banach contractive fixed-point solver with O(1)-VRAM warm-started phantom gradients."""
        B, T, _ = x.shape
        z = torch.zeros_like(x)
        res_norms: List[torch.Tensor] = []
        raw_step_norms: List[torch.Tensor] = []
        active_fracs: List[torch.Tensor] = []
        last_step_aux: Dict[str, torch.Tensor] = {}

        use_phantom = self.training and (not self.contractive_unrolled)
        m_grad = min(self.k_max, max(1, self.phantom_grad_steps))
        n_nograd = max(0, self.k_max - m_grad) if use_phantom else 0

        still_running = torch.ones((B, T), device=x.device, dtype=torch.bool)
        steps_taken = torch.zeros((B, T), device=x.device, dtype=torch.float32)
        executed_k = 0

        for k in range(self.k_max):
            if early_exit_eval and (not self.training) and (not still_running.any()):
                zero_bt = torch.zeros((B, T), device=x.device, dtype=torch.float32)
                res_norms.append(zero_bt)
                active_fracs.append(torch.tensor(0.0, device=x.device))
                continue

            executed_k += 1

            if k < n_nograd:
                with torch.no_grad():
                    z_next, last_step_aux = self._apply_contractive_step(z, x, cos, sin, constraint_fn=constraint_fn)
            else:
                if k == n_nograd and n_nograd > 0:
                    z = z.detach()
                z_next, last_step_aux = self._apply_contractive_step(z, x, cos, sin, constraint_fn=constraint_fn)

            diff_norm = torch.linalg.vector_norm((z_next - z).float(), dim=-1)
            base_norm = torch.linalg.vector_norm((x + z).float(), dim=-1) + 1e-6
            r_k = diff_norm / base_norm
            res_norms.append(r_k)
            raw_step_norms.append(diff_norm.detach())
            active_fracs.append(last_step_aux["delta_active_frac"])

            if early_exit_eval and (not self.training):
                mask_f = still_running.unsqueeze(-1).to(z.dtype)
                z = torch.where(mask_f > 0.5, z_next, z)
                steps_taken = steps_taken + still_running.float()
                still_running = still_running & (r_k >= self.residual_halt_thresh)
            else:
                z = z_next
                steps_taken = steps_taken + 1.0

        h_out = x + (self.contractive_out_scale.to(x.dtype) * z if self.contractive_out_scale is not None else z)
        af_stack = torch.stack(active_fracs)
        r_stack = torch.stack(res_norms, dim=-1)

        # Empirical Banach contraction ratio q_k = ||z_{k+1} - z_k|| / ||z_k - z_{k-1}||
        if len(raw_step_norms) >= 2:
            ratios = [
                (raw_step_norms[i] / raw_step_norms[i - 1].clamp_min(1e-6)).mean()
                for i in range(1, len(raw_step_norms))
            ]
            contraction_ratios = torch.stack(ratios)
            mean_contraction_q = contraction_ratios.mean()
            last_contraction_q = contraction_ratios[-1]
        else:
            contraction_ratios = torch.ones((1,), device=x.device)
            mean_contraction_q = torch.tensor(1.0, device=x.device)
            last_contraction_q = torch.tensor(1.0, device=x.device)

        aux: Dict[str, torch.Tensor] = {
            "expected_steps": steps_taken,
            "mean_steps": steps_taken.mean(),
            "executed_steps": torch.tensor(float(executed_k), device=x.device, dtype=torch.float32),
            "residual_norms": r_stack,
            "halt_probs": F.one_hot(
                (steps_taken.long().clamp(1, self.k_max) - 1),
                num_classes=self.k_max,
            ).float(),
            "delta_active_per_step": af_stack,
            "delta_active_mean": af_stack.mean(),
            "delta_active_decay_ratio": af_stack[-1] / af_stack[0].clamp_min(1e-6),
            "contraction_ratios": contraction_ratios,
            "mean_contraction_q": mean_contraction_q,
            "last_contraction_q": last_contraction_q,
            "final_residual_norm": r_stack[..., -1].mean().detach(),
        }
        aux.update(last_step_aux)
        return h_out, aux

    def forward(
        self,
        x: torch.Tensor,
        early_exit_eval: bool = False,
        constraint_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        B, T, _ = x.shape
        cos, sin = self.rope.get_cos_sin(T, device=x.device, dtype=x.dtype)

        if self.contractive_implicit:
            return self._forward_contractive(x, cos, sin, early_exit_eval=early_exit_eval, constraint_fn=constraint_fn)

        if not self.adaptive_depth:
            # Matched fixed-depth uniform null (exact K_fixed steps for all tokens)
            h = x
            res_norms: List[torch.Tensor] = []
            active_fracs: List[torch.Tensor] = []
            last_step_aux: Dict[str, torch.Tensor] = {}
            grad_start = max(0, self.k_fixed - self.phantom_grad_steps) if (self.implicit_adjoint and self.training) else 0
            for k in range(self.k_fixed):
                if k < grad_start:
                    with torch.no_grad():
                        h_next, last_step_aux = self._apply_step(h, k, cos, sin, constraint_fn=constraint_fn)
                else:
                    if k == grad_start and grad_start > 0:
                        h = h.detach()
                    h_next, last_step_aux = self._apply_step(h, k, cos, sin, constraint_fn=constraint_fn)
                r_k = torch.linalg.vector_norm((h_next - h).float(), dim=-1) / (
                    torch.linalg.vector_norm(h.float(), dim=-1) + 1e-6
                )
                res_norms.append(r_k)
                active_fracs.append(last_step_aux["delta_active_frac"])
                h = h_next
            steps_tensor = torch.full((B, T), float(self.k_fixed), device=x.device, dtype=torch.float32)
            af_stack = torch.stack(active_fracs)
            aux = {
                "expected_steps": steps_tensor,
                "mean_steps": steps_tensor.mean(),
                "executed_steps": torch.tensor(float(self.k_fixed), device=x.device, dtype=torch.float32),
                "residual_norms": torch.stack(res_norms, dim=-1),  # [B, T, K_fixed]
                "halt_probs": F.one_hot(
                    torch.full((B, T), self.k_fixed - 1, device=x.device, dtype=torch.long),
                    num_classes=self.k_max,
                ).float(),
                "delta_active_per_step": af_stack,
                "delta_active_mean": af_stack.mean(),
                "delta_active_decay_ratio": af_stack[-1] / af_stack[0].clamp_min(1e-6),
            }
            aux.update(last_step_aux)
            return h, aux

        # Adaptive-depth ACT + residual-norm halting in continuous latent space
        h = x
        cum_p = torch.zeros((B, T), device=x.device, dtype=torch.float32)
        still_running = torch.ones((B, T), device=x.device, dtype=torch.bool)
        x_acc = torch.zeros_like(x, dtype=torch.float32)
        expected_steps = torch.zeros((B, T), device=x.device, dtype=torch.float32)
        halt_probs_list: List[torch.Tensor] = []
        res_norms_list: List[torch.Tensor] = []
        active_fracs_list: List[torch.Tensor] = []
        last_step_aux = {}

        # H14a: O(1)-memory Jacobian-Free Backpropagation (JFB / phantom-gradient implicit adjoint).
        # Runs ALL K_max heavy refinement steps under torch.no_grad() (strictly O(1) activation memory
        # wrt K_max!), keeps tiny scalar halting logits differentiable from detached states, and attaches
        # exact phantom_grad_steps differentiable refinement step(s) at the converged fixed point x*!
        use_jfb = self.implicit_adjoint and self.training
        log_r_ref = math.log(0.25)
        executed_k = 0

        for k in range(self.k_max):
            if early_exit_eval and (not self.training) and (not still_running.any()):
                zero_bt = torch.zeros((B, T), device=x.device, dtype=torch.float32)
                halt_probs_list.append(zero_bt)
                res_norms_list.append(zero_bt)
                active_fracs_list.append(torch.tensor(0.0, device=x.device))
                continue

            executed_k += 1
            if use_jfb:
                with torch.no_grad():
                    h_next, last_step_aux = self._apply_step(h, k, cos, sin, constraint_fn=constraint_fn)
            else:
                h_next, last_step_aux = self._apply_step(h, k, cos, sin, constraint_fn=constraint_fn)

            r_k = torch.linalg.vector_norm((h_next - h).float(), dim=-1) / (
                torch.linalg.vector_norm(h.float(), dim=-1) + 1e-6
            )
            res_norms_list.append(r_k)
            active_fracs_list.append(last_step_aux["delta_active_frac"])

            if early_exit_eval and (not self.training):
                mask_f = still_running.unsqueeze(-1).to(h.dtype)
                h = torch.where(mask_f > 0.5, h_next, h)
            else:
                h = h_next

            # Halting probability h_k in (0, 1) with centered log residual norm
            h_for_halt = h.detach() if use_jfb else h
            r_for_halt = r_k.detach() if use_jfb else r_k
            h_normed = self.halt_norm(h_for_halt)
            logit_k = (
                self.halt_proj(h_normed).squeeze(-1).float()
                + self.halt_res_coeff.float() * (torch.log(r_for_halt.clamp_min(1e-6)) - log_r_ref)
                + self.halt_step_bias[k].float()
            )
            p_raw = torch.sigmoid(logit_k)

            if k == self.k_max - 1:
                p_k = (1.0 - cum_p).clamp_min(0.0)
            else:
                rem = (1.0 - cum_p).clamp_min(0.0)
                if early_exit_eval and (not self.training):
                    res_done = (r_k < self.residual_halt_thresh) & (k >= 0)
                    p_raw = torch.where(res_done, torch.ones_like(p_raw), p_raw)
                p_k = torch.minimum(p_raw, rem)
                close_done = (cum_p + p_k) >= (1.0 - self.halt_eps)
                p_k = torch.where(close_done, rem, p_k)

            p_k = torch.where(still_running, p_k, torch.zeros_like(p_k))
            cum_p = cum_p + p_k
            still_running = cum_p < (1.0 - self.halt_eps)

            x_acc = x_acc + p_k.unsqueeze(-1) * h_for_halt.float()
            expected_steps = expected_steps + float(k + 1) * p_k
            halt_probs_list.append(p_k)

        total_p = cum_p.clamp_min(1e-6).unsqueeze(-1)
        x_exact = (x_acc / total_p).to(x.dtype)

        if use_jfb:
            # Exact O(1)-memory JFB phantom gradient at converged fixed point x* with zeroth-order
            # Neumann input-embedding bypass: h_ph_in == x_exact in value while preserving d(x*)/d(x_0) = I!
            h_ph = x + (x_exact - x).detach()
            k_start = max(0, self.k_max - self.phantom_grad_steps)
            for kp in range(k_start, self.k_max):
                h_ph, _ = self._apply_step(h_ph, kp, cos, sin, constraint_fn=constraint_fn)
            # Combine exact halting-gate grad (via x_exact) with exact phantom operator + input grad (via h_ph)
            x_out = x_exact + (h_ph - h_ph.detach())
        else:
            x_out = x_exact
        af_stack = torch.stack(active_fracs_list)

        aux = {
            "expected_steps": expected_steps,                        # [B, T]
            "mean_steps": expected_steps.mean(),                     # scalar
            "executed_steps": torch.tensor(float(executed_k), device=x.device, dtype=torch.float32),
            "residual_norms": torch.stack(res_norms_list, dim=-1),   # [B, T, K_max]
            "halt_probs": torch.stack(halt_probs_list, dim=-1),      # [B, T, K_max]
            "delta_active_per_step": af_stack,                       # [K_max]
            "delta_active_mean": af_stack.mean(),                    # scalar
            "delta_active_decay_ratio": af_stack[-1] / af_stack[0].clamp_min(1e-6),
        }
        aux.update(last_step_aux)
        return x_out, aux
