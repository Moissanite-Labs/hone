"""H5: Surprise-Weighted / Failure-Boundary MDL Objective vs Matched Uniform-CE Null.

Implements a lower-clamped, sequence-renormalised variant of §2 P5:
    w_raw_{it} = clamp_min(1 + alpha * (p_err_{it} - p_bar_i), 0.1)
    w_{it}     = w_raw_{it} / mean_t(w_raw_{it})
where p_err_{it} = 1 - p_theta(y_{it} | x_{i,<t}) (detached) and p_bar_i is the sequence-mean
error probability over valid tokens. Note two properties:
1. Pre-registration deviation: the lower clamp at 0.1 and per-sequence renormalisation prevent
   zero/negative weights when alpha > 1 or p_bar_i is high while preserving mean_t(w_{it}) == 1.0.
2. Single-target-token degeneracy: on tasks with only 1 supervised token per sequence
   (all other positions masked by ignore_index, e.g. Suite B), seq_valid == 1, so p_bar_i == p_err_{it}
   and w_{it} == 1.0 identically regardless of alpha. H5 reweighting is only active on multi-token
   supervised sequences (max_valid_per_seq > 1).

Combines with:
- Differentiable ponder-budget MDL regularization around k_target (for H4 adaptive depth)
- Contractive residual penalty encouraging monotonic refinement r_k <= 0.95 * r_{k-1} (H3).

When surprise_weight_alpha == 0.0, reduces identically to standard uniform cross-entropy.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .config import HoneConfig


def compute_hone_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    aux: Optional[Dict[str, torch.Tensor]],
    cfg: HoneConfig,
    ignore_index: int = -100,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute Hone failure-boundary MDL loss and unweighted raw CE for fair evaluation.

    Args:
        logits: [B, T, V]
        targets: [B, T]
        aux: auxiliary diagnostics dict from model forward pass
        cfg: HoneConfig controlling H5 alpha, ponder weight, and contraction weight
        ignore_index: target mask value

    Returns:
        total_loss: differentiable scalar training loss
        metrics: dict containing raw_ce (always unweighted), weighted_ce, ponder_loss,
                 contraction_loss, mean_steps, mean_weight, weight_std
    """
    B, T, V = logits.shape
    ce_flat = F.cross_entropy(
        logits.float().reshape(B * T, V),
        targets.reshape(B * T),
        ignore_index=ignore_index,
        reduction="none",
    )
    ce = ce_flat.view(B, T)
    valid = (targets != ignore_index)
    valid_f = valid.float()
    total_valid = valid_f.sum().clamp_min(1.0)

    raw_ce = (ce * valid_f).sum() / total_valid

    # H5: Failure-boundary surprise weights w_{it} = 1 + alpha * (p_err_{it} - p_bar_i)
    alpha = float(cfg.surprise_weight_alpha)
    if alpha > 0.0:
        with torch.no_grad():
            p_err = 1.0 - torch.exp(-ce.detach().clamp(0.0, 20.0))
            seq_valid = valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            p_bar = (p_err * valid_f).sum(dim=-1, keepdim=True) / seq_valid
            w_raw = (1.0 + alpha * (p_err - p_bar)).clamp_min(0.1)
            # Re-normalize per sequence over valid tokens so mean_t(w_{it}) == 1.0 exactly
            w_mean = (w_raw * valid_f).sum(dim=-1, keepdim=True) / seq_valid
            w = w_raw / w_mean.clamp_min(1e-6)
        weighted_ce = (w * ce * valid_f).sum() / total_valid
        mean_w = (w * valid_f).sum() / total_valid
        std_w = (((w - mean_w).pow(2) * valid_f).sum() / total_valid).sqrt()
    else:
        weighted_ce = raw_ce
        mean_w = torch.tensor(1.0, device=logits.device)
        std_w = torch.tensor(0.0, device=logits.device)

    ponder_loss = torch.tensor(0.0, device=logits.device)
    contraction_loss = torch.tensor(0.0, device=logits.device)
    mean_steps = torch.tensor(float(cfg.k_fixed), device=logits.device)

    if aux is not None:
        if "expected_steps" in aux:
            exp_steps = aux["expected_steps"].float()
            mean_steps = (exp_steps * valid_f).sum() / total_valid
            if cfg.adaptive_depth and (not cfg.contractive_implicit) and cfg.ponder_loss_weight > 0.0:
                # Anchor batch mean depth near k_target while leaving cross-token allocation free
                budget_err = (mean_steps - float(cfg.k_target)).pow(2)
                # Tiny efficiency pressure toward lower depth when accuracy is saturated
                ponder_loss = cfg.ponder_loss_weight * (budget_err + 0.05 * (mean_steps / float(cfg.k_max)))

        if "residual_norms" in aux and cfg.contraction_loss_weight > 0.0:
            r_norms = aux["residual_norms"].float()  # [B, T, K]
            if r_norms.shape[-1] >= 2:
                # Encourage contractive trajectories r_k <= target_q * r_{k-1}
                target_q = min(0.95, float(cfg.contractive_gamma)) if cfg.contractive_implicit else 0.95
                growth = F.relu(r_norms[..., 1:] - target_q * r_norms[..., :-1])
                contraction_loss = cfg.contraction_loss_weight * (
                    (growth.mean(dim=-1) * valid_f).sum() / total_valid
                )

    total_loss = weighted_ce + ponder_loss + contraction_loss
    max_valid_per_seq = valid_f.sum(dim=-1).max().detach()
    metrics = {
        "total_loss": total_loss.detach(),
        "raw_ce": raw_ce.detach(),
        "weighted_ce": weighted_ce.detach(),
        "ponder_loss": ponder_loss.detach(),
        "contraction_loss": contraction_loss.detach(),
        "mean_steps": mean_steps.detach(),
        "mean_weight": mean_w.detach(),
        "weight_std": std_w.detach(),
        "max_valid_per_seq": max_valid_per_seq,
    }
    return total_loss, metrics
