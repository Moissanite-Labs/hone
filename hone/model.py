"""Full HoneModel and strictly iso-param / iso-FLOP matched BaselineTransformer."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import HoneConfig
from .gauge import GaugeSphereLinear, RotaryCache, StandardRMSNorm, apply_rope, make_norm
from .quant_sram import GaugeQuantLinear
from .refine import IterativeRefinementCore


class HoneModel(nn.Module):
    """Complete Hone iterative quotient-manifold statistical refinement engine."""

    def __init__(self, cfg: HoneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        self.in_norm = make_norm(
            cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps,
            learnable_scale=cfg.sphere_learnable_scale,
        )
        self.core = IterativeRefinementCore(cfg)
        self.out_norm = make_norm(
            cfg.d_model, use_sphere_norm=cfg.use_sphere_norm, eps=cfg.gauge_eps,
            learnable_scale=cfg.sphere_learnable_scale,
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    @torch.no_grad()
    def retract_sphere_weights_(self) -> None:
        """Optional Riemannian retraction keeping all GaugeSphereLinear rows unit-norm."""
        for m in self.modules():
            if isinstance(m, GaugeSphereLinear):
                m.project_weights_()

    def forward(
        self,
        input_ids: torch.Tensor,
        early_exit_eval: bool = False,
        constraint_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Defer Wishart curvature EMA updates until the full iterative forward pass finishes so
        # shared refinement iterations k = 0..K_max-1 all see the same pre-batch EMA (strict train-mode causality).
        deferred_layers = (
            [
                m for m in self.modules()
                if isinstance(m, GaugeQuantLinear) and m.quant_mode != "none" and m.use_wishart_quant
            ]
            if self.training
            else []
        )
        for m in deferred_layers:
            m._defer_ema_update = True
        try:
            x = self.tok_emb(input_ids)
            if self.cfg.use_sphere_norm:
                x = self.in_norm(x)
            h, aux = self.core(x, early_exit_eval=early_exit_eval, constraint_fn=constraint_fn)
            h = self.out_norm(h)
            logits = self.lm_head(h)
            return logits, aux
        finally:
            for m in deferred_layers:
                m.flush_curvature_ema()
                m._defer_ema_update = False


# --------------------------------------------------------------------------- #
# Strictly Matched Modern Transformer Baseline (RMSNorm + RoPE + SwiGLU + GQA)#
# --------------------------------------------------------------------------- #

class BaselineAttention(nn.Module):
    def __init__(self, cfg: HoneConfig, init_out_scale: float) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = cfg.dropout

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.d_model, bias=False)

        std = 1.0 / math.sqrt(float(cfg.d_model))
        for w in (self.wq, self.wk, self.wv):
            nn.init.normal_(w.weight, mean=0.0, std=std)
        nn.init.normal_(self.wo.weight, mean=0.0, std=std * init_out_scale)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.wo(out.transpose(1, 2).contiguous().view(B, T, self.d_model))


class BaselineBlock(nn.Module):
    def __init__(self, cfg: HoneConfig) -> None:
        super().__init__()
        init_out_scale = 1.0 / math.sqrt(2.0 * float(max(1, cfg.n_baseline_layers)))
        self.norm1 = StandardRMSNorm(cfg.d_model, eps=1e-6)
        self.attn = BaselineAttention(cfg, init_out_scale=init_out_scale)
        self.norm2 = StandardRMSNorm(cfg.d_model, eps=1e-6)
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff_baseline, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff_baseline, bias=False)
        self.w_down = nn.Linear(cfg.d_ff_baseline, cfg.d_model, bias=False)

        std_in = 1.0 / math.sqrt(float(cfg.d_model))
        std_down = init_out_scale / math.sqrt(float(cfg.d_ff_baseline))
        nn.init.normal_(self.w_gate.weight, mean=0.0, std=std_in)
        nn.init.normal_(self.w_up.weight, mean=0.0, std=std_in)
        nn.init.normal_(self.w_down.weight, mean=0.0, std=std_down)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x


class BaselineTransformer(nn.Module):
    """Modern RMSNorm + RoPE + SwiGLU + GQA Transformer matched to Hone params & FLOPs."""

    def __init__(self, cfg: HoneConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        self.rope = RotaryCache(cfg.head_dim, cfg.max_seq_len, theta=cfg.rope_theta)
        self.blocks = nn.ModuleList([BaselineBlock(cfg) for _ in range(cfg.n_baseline_layers)])
        self.out_norm = StandardRMSNorm(cfg.d_model, eps=1e-6)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        else:
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        early_exit_eval: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        del early_exit_eval
        B, T = input_ids.shape
        x = self.tok_emb(input_ids)
        cos, sin = self.rope.get_cos_sin(T, device=x.device, dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.out_norm(x))
        steps = torch.full((B, T), float(self.cfg.n_baseline_layers), device=x.device, dtype=torch.float32)
        return logits, {
            "expected_steps": steps,
            "mean_steps": steps.mean(),
            "executed_steps": torch.tensor(float(self.cfg.n_baseline_layers), device=x.device, dtype=torch.float32),
        }


def compute_model_profile(
    model: nn.Module,
    seq_len: int,
    mean_k: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute exact parameter count, non-embedding params, and active matmul FLOPs/token."""
    total_params = sum(p.numel() for p in model.parameters())
    emb_params = int(model.tok_emb.weight.numel()) if hasattr(model, "tok_emb") else 0
    non_emb_params = total_params - emb_params

    cfg: HoneConfig = model.cfg  # type: ignore[assignment]
    d = cfg.d_model
    d_kv = cfg.n_kv_heads * cfg.head_dim

    # LM head matmul FLOPs/token (multiply-add = 2 FLOPs)
    lm_head_flops = 2 * d * cfg.vocab_size

    if isinstance(model, BaselineTransformer):
        attn_proj_per_layer = 2 * (d * d + 2 * d * d_kv + d * d)
        attn_sdpa_per_layer = 4 * seq_len * d
        ffn_per_layer = 2 * 3 * d * cfg.d_ff_baseline
        non_emb_flops = cfg.n_baseline_layers * (attn_proj_per_layer + attn_sdpa_per_layer + ffn_per_layer)
        return {
            "arch": "BaselineTransformer",
            "total_params": total_params,
            "emb_params": emb_params,
            "non_emb_params": non_emb_params,
            "effective_steps": float(cfg.n_baseline_layers),
            "non_emb_flops_per_tok": int(round(non_emb_flops)),
            "total_flops_per_tok": int(round(non_emb_flops + lm_head_flops)),
            "core_weight_bytes_fp32": non_emb_params * 4,
            "core_weight_bytes_quant": non_emb_params * 4,
        }

    # HoneModel accounting (supports both dense GaugeQuantLinear and O(d log d) ButterflyOrthogonalLinear)
    k_eff = float(mean_k) if mean_k is not None else (
        float(cfg.k_target) if cfg.adaptive_depth else float(cfg.k_fixed)
    )

    def _lin_flops(mod: nn.Module) -> int:
        if hasattr(mod, "active_flops_per_token"):
            return int(mod.active_flops_per_token())
        return 2 * int(mod.in_features) * int(mod.out_features)

    core_step_flops = 0
    for blk in model.core.blocks:
        attn_proj = _lin_flops(blk.attn.wq) + _lin_flops(blk.attn.wk) + _lin_flops(blk.attn.wv) + _lin_flops(blk.attn.wo)
        attn_sdpa = 4 * seq_len * d
        if not blk.ffn.use_sparse:
            ffn_f = _lin_flops(blk.ffn.w_gate) + _lin_flops(blk.ffn.w_up) + _lin_flops(blk.ffn.w_down)
        else:
            exp0 = blk.ffn.experts[0]
            ffn_f = blk.ffn.top_k * (_lin_flops(exp0["gate"]) + _lin_flops(exp0["up"]) + _lin_flops(exp0["down"]))
        core_step_flops += attn_proj + attn_sdpa + ffn_f

    mem_step_flops = model.core.memory.active_flops_per_token() if model.core.memory is not None else 0
    wb_step_flops = model.core.woodbury_ctx.active_flops_per_token() if getattr(model.core, "woodbury_ctx", None) is not None else 0
    bf_mix_flops = model.core.butterfly_mixer.active_flops_per_token() if getattr(model.core, "butterfly_mixer", None) is not None else 0
    route_flops = (2 * d * 3) if getattr(model.core, "path_router", None) is not None else 0
    halt_step_flops = 2 * d if cfg.adaptive_depth else 0
    non_emb_flops = k_eff * (core_step_flops + mem_step_flops + wb_step_flops + bf_mix_flops + route_flops + halt_step_flops)

    core_params = sum(p.numel() for p in model.core.blocks.parameters())
    mem_params = sum(p.numel() for p in model.core.memory.parameters()) if model.core.memory is not None else 0

    bits_per_core_weight = {
        "none": 32.0,
        "ternary": 1.60,
        "q2": 2.00,
        "q4": 4.00,
    }[cfg.quant_mode]

    return {
        "arch": "HoneModel",
        "total_params": total_params,
        "emb_params": emb_params,
        "non_emb_params": non_emb_params,
        "core_params": core_params,
        "memory_params": mem_params,
        "effective_steps": k_eff,
        "non_emb_flops_per_tok": int(round(non_emb_flops)),
        "total_flops_per_tok": int(round(non_emb_flops + lm_head_flops)),
        "core_bits_per_weight": bits_per_core_weight,
        "core_weight_bytes_fp32": int(core_params * 4),
        "core_weight_bytes_quant": int(round(core_params * bits_per_core_weight / 8.0)),
    }


def analytical_profile_from_config(cfg: HoneConfig, kind: str) -> Dict[str, int]:
    """Zero-allocation analytical parameter & FLOP count for large Scale-1/2 configs."""
    d = cfg.d_model
    d_kv = cfg.n_kv_heads * cfg.head_dim
    emb = cfg.vocab_size * d
    if kind == "baseline":
        per_layer_p = (d * d + 2 * d * d_kv + d * d) + (3 * d * cfg.d_ff_baseline) + 2 * d
        total_p = emb + cfg.n_baseline_layers * per_layer_p + d
        per_layer_f = 2 * (d * d + 2 * d * d_kv + d * d + 3 * d * cfg.d_ff_baseline) + 4 * cfg.max_seq_len * d
        return {
            "total_params": int(total_p),
            "non_emb_flops_per_tok": int(cfg.n_baseline_layers * per_layer_f),
        }
    # HoneModel analytical count
    scale_p = (d + 2 * d_kv + d + 2 * cfg.d_ff + d) if cfg.gauge_mode == "sphere" else 0
    kb_p = (cfg.n_kv_heads * cfg.head_dim) if cfg.use_key_bias_gauge else 0
    norm_p = 0 if cfg.use_sphere_norm else 2 * d
    block_p = (d * d + 2 * d * d_kv + d * d) + (3 * d * cfg.d_ff) + scale_p + kb_p + norm_p
    step_p = cfg.k_max * cfg.step_cond_rank + 2 * cfg.step_cond_rank * d + 1 + cfg.k_max
    halt_p = d + 1 + cfg.k_max
    mem_p = 0
    mem_f = 0
    if cfg.use_decoupled_memory:
        S = cfg.memory_subkeys
        dk = cfg.memory_key_dim
        dv = cfg.memory_val_dim
        mh = max(1, int(cfg.memory_heads))
        mem_p = (
            d * 2 * mh * dk
            + (2 * mh * dk if cfg.gauge_mode == "sphere" else 0)
            + 2 * S * dk
            + (S * S) * dv
            + (dv * d + (d if cfg.gauge_mode == "sphere" else 0) if dv != d else 0)
            + 1
            + (0 if cfg.use_sphere_norm else d)
        )
        mem_f = 2 * (d * 2 * mh * dk + mh * 2 * S * dk + mh * cfg.memory_top_k * dv + (dv * d if dv != d else 0))
    wb_p = 0
    wb_f = 0
    if cfg.use_woodbury_context:
        wdk = cfg.woodbury_key_dim
        wb_p = (
            4 * d * wdk
            + ((3 * wdk + d) if cfg.gauge_mode == "sphere" else 0)
            + 1
            + (0 if cfg.use_sphere_norm else d)
        )
        wb_f = 2 * 4 * d * wdk + 4 * wdk * wdk
    bf_p = 0
    bf_f = 0
    if cfg.use_butterfly_step_mixer:
        p_pow = 1
        while p_pow < d:
            p_pow <<= 1
        n_stages = int(round(math.log2(p_pow)))
        bf_p = cfg.butterfly_mixer_stacks * n_stages * (p_pow // 2) + 1
        bf_f = 4 * cfg.butterfly_mixer_stacks * n_stages * p_pow
    route_p = 0
    route_f = 0
    if cfg.use_hierarchical_routing:
        route_p = 3 * d + 3 + 3 * cfg.k_max + (0 if cfg.use_sphere_norm else d)
        route_f = 2 * 3 * d
    total_p = emb + cfg.n_core_layers * block_p + step_p + halt_p + mem_p + wb_p + bf_p + route_p
    k_eff = float(cfg.k_target) if cfg.adaptive_depth else float(cfg.k_fixed)
    core_f = cfg.n_core_layers * (2 * (d * d + 2 * d * d_kv + d * d + 3 * d * cfg.d_ff) + 4 * cfg.max_seq_len * d)
    non_emb_f = k_eff * (core_f + mem_f + wb_f + bf_f + route_f + (2 * d if cfg.adaptive_depth else 0))
    return {
        "total_params": int(total_p),
        "non_emb_flops_per_tok": int(round(non_emb_f)),
    }
