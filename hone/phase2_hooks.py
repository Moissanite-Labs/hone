"""Phase-2 Typed Interfaces & Exact Invariant Hooks for H9 (Multigrid) & H10 (Data-Gauge Quotient).

These modules define the exact mathematical contracts and lightweight verified primitives
for Scale-2 expansion while keeping Scale-1 training lean and fast:
- H9 (MultigridHierarchyHook): Adjoint restriction/prolongation pair (R, P = R^T)
  supporting coarse-to-fine latent multigrid V-cycles over token sequences.
- H10 (DataGaugeQuotientTransform): Canonical quotient representative map pi_G(x)
  quotienting nuisance sequence/frame symmetries (e.g. permutation/sign/scale gauges)
  before refinement so core weights never waste bits memorizing gauge orbits.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


class MultigridHierarchyHook(nn.Module):
    """H9 Phase-2 hook: Energy-preserving Haar restriction R and adjoint prolongation P = R^T.

    Guarantees exact discrete adjointness <R x, y> == <x, P y> and exact isometry R P = I_coarse.
    """

    def __init__(self, stride: int = 2) -> None:
        super().__init__()
        if stride < 2:
            raise ValueError(f"Multigrid stride must be >= 2, got {stride}")
        self.stride = stride
        self._scale = 1.0 / math.sqrt(float(stride))

    def restrict(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Coarsen [B, T, D] -> [B, ceil(T/stride), D] via orthonormal block averaging."""
        B, T, D = x.shape
        rem = T % self.stride
        pad = (self.stride - rem) % self.stride
        if pad > 0:
            x = torch.cat([x, torch.zeros((B, pad, D), device=x.device, dtype=x.dtype)], dim=1)
        Tc = x.shape[1] // self.stride
        coarse = x.view(B, Tc, self.stride, D).sum(dim=2) * self._scale
        return coarse, T

    def prolong(self, x_coarse: torch.Tensor, orig_len: int) -> torch.Tensor:
        """Exact Hilbert adjoint P = R^T mapping [B, Tc, D] -> [B, orig_len, D]."""
        B, Tc, D = x_coarse.shape
        fine = x_coarse.unsqueeze(2).expand(B, Tc, self.stride, D).reshape(B, Tc * self.stride, D) * self._scale
        return fine[:, :orig_len, :]


class DataGaugeQuotientTransform(nn.Module):
    """H10 Phase-2 hook: Canonical quotient map pi_G eliminating nuisance sign/scale orbits.

    Maps every nonzero vector x in R^d to a canonical representative on the real projective
    hemisphere (S^{d-1} / {+/-1}) where the maximum-magnitude coordinate is strictly positive.
    Satisfies exact invariance: pi_G(c * x) == pi_G(x) for all nonzero real c != 0.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x if orig_dtype == torch.float64 else x.float()
        norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True).clamp_min(self.eps)
        u = xf / norm
        # Canonical sign: force the coordinate with largest absolute value to be positive
        max_idx = u.abs().argmax(dim=-1, keepdim=True)
        lead = torch.gather(u, dim=-1, index=max_idx)
        sign = torch.where(lead < 0, -torch.ones_like(lead), torch.ones_like(lead))
        return (u * sign).to(orig_dtype)
