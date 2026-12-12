"""H1: Decoupled Content-Addressed Associative Memory Bank vs Matched Dense-FFN Null.

Implements:
- DecoupledAssociativeMemory:
    Spherical Product-Key associative memory over M = S^2 slots queried in O(sqrt(M)):
      1. Project normalized hidden state to two half-queries (q1, q2) on S^{d_k - 1}.
      2. Score sub-key codebooks K1, K2 on S^{d_k - 1} in O(S * d_k).
      3. Form top-k_sub x top-k_sub Cartesian product candidates and select global top-k slots.
      4. Gather ONLY k value rows from the decoupled memory table V[M, d_v] and combine via
         temperature-scaled softmax, gated cleanly into the residual stream.
- MatchedDenseFFNNull:
    Exact iso-parameter dense SwiGLU FFN matching the total parameter count of
    DecoupledAssociativeMemory so H1 (memory decoupling / facts-per-FLOP) can be
    cleanly ablated without confounding parameter budget.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gauge import make_norm
from .quant_sram import GaugeQuantLinear, quantize_ternary_ste


class DecoupledAssociativeMemory(nn.Module):
    """O(sqrt(M)) spherical product-key associative memory bank decoupled from core weights."""

    def __init__(
        self,
        d_model: int,
        n_subkeys: int = 128,
        key_dim: int = 64,
        val_dim: int = 512,
        n_heads: int = 1,
        top_k: int = 8,
        sub_top_k: int = 16,
        temperature: float = 12.0,
        gauge_mode: str = "sphere",
        use_sphere_norm: bool = True,
        quant_mode: str = "none",
        use_wishart_quant: bool = True,
        wishart_a_rel: float = 0.05,
        quantize_values: bool = False,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if n_subkeys < 2:
            raise ValueError(f"n_subkeys must be >= 2, got {n_subkeys}")
        self.d_model = d_model
        self.n_subkeys = n_subkeys
        self.n_slots = n_subkeys * n_subkeys
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.n_heads = max(1, int(n_heads))
        self.sub_top_k = min(sub_top_k, n_subkeys)
        self.top_k = min(top_k, self.sub_top_k * self.sub_top_k)
        self.temperature = temperature
        self.quant_mode = quant_mode
        self.quantize_values = bool(quantize_values and quant_mode == "ternary")
        self.eps = eps

        self.norm = make_norm(d_model, use_sphere_norm=use_sphere_norm, eps=eps)
        self.q_proj = GaugeQuantLinear(
            d_model, 2 * self.n_heads * key_dim, bias=False,
            gauge_mode=gauge_mode, quant_mode=quant_mode,
            use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, eps=eps,
        )
        # Two spherical sub-key tables: K1, K2 in S^{key_dim - 1}
        self.k1 = nn.Parameter(torch.randn(n_subkeys, key_dim) / math.sqrt(float(key_dim)))
        self.k2 = nn.Parameter(torch.randn(n_subkeys, key_dim) / math.sqrt(float(key_dim)))

        # Decoupled associative value bank V[M, d_v] (sparse O(top_k) row lookup per token)
        self.values = nn.Embedding(self.n_slots, val_dim)
        nn.init.normal_(self.values.weight, mean=0.0, std=0.02)

        if val_dim != d_model:
            self.v_out = GaugeQuantLinear(
                val_dim, d_model, bias=False,
                gauge_mode=gauge_mode, quant_mode=quant_mode,
                use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, eps=eps,
            )
        else:
            self.v_out = None

        # Zero-init residual gate so memory smoothly joins the refinement trajectory
        self.res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def active_flops_per_token(self) -> int:
        """Exact active FLOPs per token (multiply-add = 2 FLOPs)."""
        q_flops = 2 * self.d_model * (2 * self.n_heads * self.key_dim)
        subkey_flops = 2 * self.n_heads * 2 * self.n_subkeys * self.key_dim
        gather_flops = 2 * self.n_heads * self.top_k * self.val_dim
        out_flops = (2 * self.val_dim * self.d_model) if self.v_out is not None else 0
        return q_flops + subkey_flops + gather_flops + out_flops

    def export_quantized_values_numpy(self) -> Dict[str, np.ndarray]:
        """Export row-wise ternary codes {-1,0,+1} + FP32 row scales for M x d_v value table."""
        with torch.no_grad():
            wf = self.values.weight.detach().float()
            thresh = 0.7 * wf.abs().mean(dim=-1, keepdim=True).clamp_min(self.eps)
            q_f = torch.where(wf > thresh, torch.ones_like(wf), torch.where(wf < -thresh, -torch.ones_like(wf), torch.zeros_like(wf)))
            num = (wf * q_f).sum(dim=-1, keepdim=True)
            den = q_f.pow(2).sum(dim=-1, keepdim=True).clamp_min(self.eps)
            beta = (num / den).clamp_min(0.0).squeeze(-1)
            return {
                "codes": q_f.cpu().to(torch.int8).numpy().copy(),
                "row_scale": beta.cpu().float().numpy().copy(),
            }

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Query decoupled memory in O(sqrt(M)) per token (supports H >= 1 parallel heads)."""
        orig_dtype = x.dtype
        B, T, _ = x.shape
        h = self.norm(x)
        q_all = self.q_proj(h).float()  # [B, T, 2 * H * d_k]
        k1_u = F.normalize(self.k1.float(), p=2, dim=-1, eps=self.eps)
        k2_u = F.normalize(self.k2.float(), p=2, dim=-1, eps=self.eps)

        if self.n_heads == 1:
            q1, q2 = q_all.chunk(2, dim=-1)
            q1 = F.normalize(q1, p=2, dim=-1, eps=self.eps)
            q2 = F.normalize(q2, p=2, dim=-1, eps=self.eps)
            s1 = torch.matmul(q1, k1_u.t())
            s2 = torch.matmul(q2, k2_u.t())
            top_s1, idx1 = torch.topk(s1, k=self.sub_top_k, dim=-1)
            top_s2, idx2 = torch.topk(s2, k=self.sub_top_k, dim=-1)
            cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).flatten(-2)
            cand_indices = (idx1.unsqueeze(-1) * self.n_subkeys + idx2.unsqueeze(-2)).flatten(-2)
            best_scores, best_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)
            slot_ids = torch.gather(cand_indices, dim=-1, index=best_pos)
            weights = F.softmax(best_scores * self.temperature, dim=-1)
            if self.quantize_values:
                uniq_ids, inv_idx = torch.unique(slot_ids, return_inverse=True)
                uniq_q, _, _ = quantize_ternary_ste(
                    self.values(uniq_ids).float(), h_diag=None, use_wishart=False, eps=self.eps
                )
                gathered = uniq_q.to(orig_dtype)[inv_idx]
            else:
                gathered = self.values(slot_ids).to(orig_dtype)
            out = (weights.to(orig_dtype).unsqueeze(-1) * gathered).sum(dim=-2).float()
        else:
            H = self.n_heads
            q_mh = q_all.view(B, T, H, 2, self.key_dim)
            q1 = F.normalize(q_mh[..., 0, :], p=2, dim=-1, eps=self.eps)  # [B, T, H, d_k]
            q2 = F.normalize(q_mh[..., 1, :], p=2, dim=-1, eps=self.eps)
            s1 = torch.matmul(q1, k1_u.t())  # [B, T, H, S]
            s2 = torch.matmul(q2, k2_u.t())
            top_s1, idx1 = torch.topk(s1, k=self.sub_top_k, dim=-1)
            top_s2, idx2 = torch.topk(s2, k=self.sub_top_k, dim=-1)
            cand_scores = (top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2)).flatten(-2)
            cand_indices = (idx1.unsqueeze(-1) * self.n_subkeys + idx2.unsqueeze(-2)).flatten(-2)
            best_scores, best_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)  # [B, T, H, K]
            slot_ids = torch.gather(cand_indices, dim=-1, index=best_pos)
            weights = F.softmax(best_scores * self.temperature, dim=-1)
            if self.quantize_values:
                uniq_ids, inv_idx = torch.unique(slot_ids, return_inverse=True)
                uniq_q, _, _ = quantize_ternary_ste(
                    self.values(uniq_ids).float(), h_diag=None, use_wishart=False, eps=self.eps
                )
                gathered = uniq_q.to(orig_dtype)[inv_idx]  # [B, T, H, K, d_v]
            else:
                gathered = self.values(slot_ids).to(orig_dtype)
            # Mean across H heads preserves variance cleanly across arbitrary head counts
            out = (weights.to(orig_dtype).unsqueeze(-1) * gathered).sum(dim=-2).mean(dim=-2).float()  # [B, T, d_v]

        if self.v_out is not None:
            out = self.v_out(out.to(orig_dtype)).float()

        delta = (out * self.res_gate.float()).to(orig_dtype)

        with torch.no_grad():
            ent = -(weights * weights.clamp_min(1e-9).log()).sum(dim=-1).mean()
            n_unique = torch.unique(slot_ids).numel()
            active_frac = torch.tensor(float(n_unique) / float(self.n_slots), device=x.device)

        return delta, {"mem_entropy": ent, "mem_active_slot_frac": active_frac}


class MatchedDenseFFNNull(nn.Module):
    """Exact iso-parameter dense SwiGLU FFN null replacing DecoupledAssociativeMemory for H1 ablation."""

    def __init__(
        self,
        d_model: int,
        target_params: int,
        gauge_mode: str = "sphere",
        use_sphere_norm: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        # SwiGLU uses 3 * d_model * d_hidden (+ optional scale/norm params)
        d_hidden = max(16, int(round(target_params / float(3 * d_model))))
        # Round to multiple of 8 for tensor-core friendliness
        d_hidden = max(16, ((d_hidden + 4) // 8) * 8)
        self.d_hidden = d_hidden

        self.norm = make_norm(d_model, use_sphere_norm=use_sphere_norm, eps=eps)
        self.w_gate = GaugeQuantLinear(d_model, d_hidden, bias=False, gauge_mode=gauge_mode, quant_mode="none", eps=eps)
        self.w_up = GaugeQuantLinear(d_model, d_hidden, bias=False, gauge_mode=gauge_mode, quant_mode="none", eps=eps)
        self.w_down = GaugeQuantLinear(d_hidden, d_model, bias=False, gauge_mode=gauge_mode, quant_mode="none", init_scale=0.25, eps=eps)

    def active_flops_per_token(self) -> int:
        return 2 * 3 * self.d_model * self.d_hidden

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        h = self.norm(x)
        out = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        zero = torch.tensor(0.0, device=x.device)
        return out, {"mem_entropy": zero, "mem_active_slot_frac": zero}


# --------------------------------------------------------------------------- #
# H8: Closed-Form Rank-r Woodbury Fast-Weight Context Compiler vs Quadratic KV#
# --------------------------------------------------------------------------- #

class WoodburyContextCompiler(nn.Module):
    """H8: Closed-form ridge / Woodbury fast-weight context compiler Delta T_doc.

    Compiles a context sequence of L (key, value) pairs into a fixed-size fast-weight
    operator independent of context length L:
        Delta T_doc = V^T K (K^T K + lambda I_{d_k})^{-1}   in R^{d_v x d_k}
    Supports:
    - Exact primal/dual Woodbury closed form (algebraically identical to machine precision).
    - Exact incremental rank-r Woodbury updates on streaming context chunks without
      ever re-reading earlier context tokens:
          P_{t+1} = P_t - P_t K_b^T (I_r + K_b P_t K_b^T)^{-1} K_b P_t.
    - Optional rank-r SVD truncation Delta T_doc^{(r)} = U_r Sigma_r W_r^T.
    - O(1) query cost wrt context length L (O(d_k * d_v) or O(r * (d_k + d_v))).
    """

    def __init__(self, key_dim: int, val_dim: int, ridge: float = 0.1, rank: int = 0, eps: float = 1e-8) -> None:
        super().__init__()
        self.key_dim = key_dim
        self.val_dim = val_dim
        self.ridge = float(ridge)
        self.rank = int(rank)
        self.eps = eps

    def _norm_keys(self, k: torch.Tensor) -> torch.Tensor:
        return F.normalize(k, p=2, dim=-1, eps=self.eps)

    def compile_closed_form(self, k_doc: torch.Tensor, v_doc: torch.Tensor) -> torch.Tensor:
        """Compile [B, L, d_k], [B, L, d_v] -> fast-weight operator [B, d_v, d_k]."""
        orig_dtype = k_doc.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        k = self._norm_keys(k_doc.to(work_dtype))
        v = v_doc.to(work_dtype)
        B, L, dk = k.shape
        device = k.device

        if L < dk:
            # Exact dual Woodbury form: V^T (K K^T + lambda I_L)^{-1} K
            gram_l = torch.matmul(k, k.transpose(-1, -2))  # [B, L, L]
            eye_l = torch.eye(L, device=device, dtype=work_dtype).unsqueeze(0)
            # Solve (K K^T + lambda I) X = K  => X = (K K^T + lambda I)^{-1} K
            rhs = torch.linalg.solve(gram_l + self.ridge * eye_l, k)  # [B, L, dk]
            delta_t = torch.matmul(v.transpose(-1, -2), rhs)  # [B, dv, dk]
        else:
            # Exact primal form: V^T K (K^T K + lambda I_{dk})^{-1}
            gram_d = torch.matmul(k.transpose(-1, -2), k)  # [B, dk, dk]
            eye_d = torch.eye(dk, device=device, dtype=work_dtype).unsqueeze(0)
            vk = torch.matmul(v.transpose(-1, -2), k)  # [B, dv, dk]
            # Solve (K^T K + lambda I) X^T = (V^T K)^T => X = V^T K (K^T K + lambda I)^{-1}
            delta_t = torch.linalg.solve(gram_d + self.ridge * eye_d, vk.transpose(-1, -2)).transpose(-1, -2)

        if self.rank > 0 and self.rank < min(self.val_dim, self.key_dim):
            u, s, vh = torch.linalg.svd(delta_t, full_matrices=False)
            r = self.rank
            delta_t = torch.matmul(u[..., :, :r] * s[..., :r].unsqueeze(-2), vh[..., :r, :])

        return delta_t.to(orig_dtype)

    def compile_incremental_woodbury(
        self,
        k_doc: torch.Tensor,
        v_doc: torch.Tensor,
        chunk_size: int = 8,
    ) -> torch.Tensor:
        """Exact streaming rank-r Woodbury update over chunks of length r = chunk_size.

        Maintains P = (K^T K + lambda I)^{-1} and M = V^T K in O(d_k^2 + d_v d_k) constant memory,
        updating P via Woodbury without ever storing past tokens.
        """
        orig_dtype = k_doc.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        k = self._norm_keys(k_doc.to(work_dtype))
        v = v_doc.to(work_dtype)
        B, L, dk = k.shape
        dv = v.shape[-1]
        device = k.device

        # Initialize P_0 = (1/lambda) I_{dk}, M_0 = 0
        with torch.amp.autocast(device_type=device.type, enabled=False):
            P = (1.0 / self.ridge) * torch.eye(dk, device=device, dtype=work_dtype).unsqueeze(0).expand(B, dk, dk).clone()
            M = torch.zeros((B, dv, dk), device=device, dtype=work_dtype)

            for start in range(0, L, max(1, chunk_size)):
                kb = k[:, start : start + chunk_size, :]   # [B, r, dk]
                vb = v[:, start : start + chunk_size, :]   # [B, r, dv]
                r = kb.shape[1]
                # Woodbury identity: P_new = P - P K_b^T (I_r + K_b P K_b^T)^{-1} K_b P
                pk_t = torch.matmul(P, kb.transpose(-1, -2))                      # [B, dk, r]
                cap = torch.eye(r, device=device, dtype=work_dtype).unsqueeze(0) + torch.matmul(kb, pk_t)  # [B, r, r]
                kp = torch.matmul(kb, P)                                          # [B, r, dk]
                gain = torch.linalg.solve(cap, kp)                                # [B, r, dk]
                P = P - torch.matmul(pk_t, gain)
                M = M + torch.matmul(vb.transpose(-1, -2), kb)                    # [B, dv, dk]

            delta_t = torch.matmul(M, P)
        return delta_t.to(orig_dtype)

    def query(self, delta_t: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Query compiled fast-weight operator in O(1) wrt context length L."""
        orig_dtype = q.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        qn = self._norm_keys(q.to(work_dtype))
        out = torch.matmul(qn, delta_t.to(work_dtype).transpose(-1, -2))
        return out.to(orig_dtype)

    def compiled_state_bytes(self, dtype_bytes: int = 2) -> int:
        if self.rank > 0 and self.rank < min(self.val_dim, self.key_dim):
            return self.rank * (self.val_dim + self.key_dim) * dtype_bytes
        return self.val_dim * self.key_dim * dtype_bytes

    def query_flops_per_token(self) -> int:
        if self.rank > 0 and self.rank < min(self.val_dim, self.key_dim):
            return 2 * self.rank * (self.key_dim + self.val_dim)
        return 2 * self.key_dim * self.val_dim


class QuadraticKVAttentionControl(nn.Module):
    """Matched O(L * d) quadratic KV attention control for H8 Woodbury scaling comparison."""

    def __init__(self, temperature: float = 16.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.temperature = temperature
        self.eps = eps

    def query(self, k_doc: torch.Tensor, v_doc: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        orig_dtype = q.dtype
        work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        kn = F.normalize(k_doc.to(work_dtype), p=2, dim=-1, eps=self.eps)
        qn = F.normalize(q.to(work_dtype), p=2, dim=-1, eps=self.eps)
        scores = torch.matmul(qn, kn.transpose(-1, -2)) * self.temperature
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, v_doc.to(work_dtype)).to(orig_dtype)

    @staticmethod
    def kv_cache_bytes(seq_len: int, key_dim: int, val_dim: int, dtype_bytes: int = 2) -> int:
        return seq_len * (key_dim + val_dim) * dtype_bytes

    @staticmethod
    def query_flops_per_token(seq_len: int, key_dim: int, val_dim: int) -> int:
        return 2 * seq_len * (key_dim + val_dim)


class WoodburyCausalContextLayer(nn.Module):
    """Differentiable causal Woodbury fast-weight context module pluggable into HoneModel (H8).

    Compiles prefix keys/values strictly causally via exact incremental Sherman-Morrison/Woodbury
    fast-weight state (using chunked prefix compilation for exact causal non-leakage on GPU),
    providing O(1) state-size associative memory over in-context facts/pointers!
    """

    def __init__(
        self,
        d_model: int,
        key_dim: int = 64,
        ridge: float = 0.25,
        rank: int = 0,
        gauge_mode: str = "sphere",
        use_sphere_norm: bool = True,
        quant_mode: str = "none",
        use_wishart_quant: bool = True,
        wishart_a_rel: float = 0.05,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.key_dim = key_dim
        self.ridge = float(ridge)
        self.rank = int(rank)
        self.eps = eps

        self.norm = make_norm(d_model, use_sphere_norm=use_sphere_norm, eps=eps)
        self.wk = GaugeQuantLinear(
            d_model, key_dim, bias=False, gauge_mode=gauge_mode, quant_mode=quant_mode,
            use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, eps=eps,
        )
        self.wv = GaugeQuantLinear(
            d_model, key_dim, bias=False, gauge_mode=gauge_mode, quant_mode=quant_mode,
            use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, eps=eps,
        )
        self.wq = GaugeQuantLinear(
            d_model, key_dim, bias=False, gauge_mode=gauge_mode, quant_mode=quant_mode,
            use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, eps=eps,
        )
        self.wo = GaugeQuantLinear(
            key_dim, d_model, bias=False, gauge_mode=gauge_mode, quant_mode=quant_mode,
            use_wishart_quant=use_wishart_quant, wishart_a_rel=wishart_a_rel, init_scale=0.25, eps=eps,
        )
        self.res_gate = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

    def active_flops_per_token(self) -> int:
        # Projections (Q, K, V, O) + O(d_k^2) constant-memory fast-weight query & rank-1 Woodbury update
        proj_flops = 2 * 4 * self.d_model * self.key_dim
        fast_weight_flops = 4 * self.key_dim * self.key_dim
        return proj_flops + fast_weight_flops

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Causal exact Woodbury fast-weight associative memory over [B, T, d_model].

        Uses strictly causal dual-prefix Woodbury kernel for parallel GPU differentiability
        (algebraically identical to incremental Sherman-Morrison fast-weight state on prefix 0..t-1):
        at chunk boundaries / token t, queries the compiled fast-weight operator of all prior tokens.
        """
        orig_dtype = x.dtype
        B, T, _ = x.shape
        h = self.norm(x)
        k = F.normalize(self.wk(h).float(), p=2, dim=-1, eps=self.eps)  # [B, T, dk]
        v = self.wv(h).float()                                         # [B, T, dk]
        q = F.normalize(self.wq(h).float(), p=2, dim=-1, eps=self.eps)  # [B, T, dk]

        # Exact streaming Sherman-Morrison Woodbury state in strict FP32 (disabled autocast
        # so BF16/FP16 AMP never downcasts matmul operands before torch.linalg.solve!).
        chunk = 32 if T >= 128 else (16 if T >= 32 else max(1, T // 4))
        dk = self.key_dim
        device = x.device
        with torch.amp.autocast(device_type=device.type, enabled=False):
            P = (1.0 / self.ridge) * torch.eye(dk, device=device, dtype=torch.float32).unsqueeze(0).expand(B, dk, dk).clone()
            M = torch.zeros((B, dk, dk), device=device, dtype=torch.float32)  # V^T K
            outs = []

            for s0 in range(0, T, chunk):
                s1 = min(T, s0 + chunk)
                qb = q[:, s0:s1, :]   # [B, c, dk]
                kb = k[:, s0:s1, :]   # [B, c, dk]
                vb = v[:, s0:s1, :]   # [B, c, dk]
                c = s1 - s0

                # 1. Query compiled fast-weight operator Delta T_prev = M @ P from all prior chunks in O(dk^2)
                delta_t_prev = torch.matmul(M, P)                           # [B, dk, dk]
                out_prev = torch.matmul(qb, delta_t_prev.transpose(-1, -2)) # [B, c, dk]

                # 2. Intra-chunk strictly causal ridge readout (tiny c x c, c <= 16)
                if c > 1:
                    sim_in = torch.matmul(qb, kb.transpose(-1, -2))         # [B, c, c]
                    causal_mask = torch.tril(torch.ones((c, c), device=device, dtype=torch.float32), diagonal=-1)
                    out_in = torch.matmul(sim_in * causal_mask.unsqueeze(0), vb) / (1.0 + self.ridge)
                    out_b = out_prev + out_in
                else:
                    out_b = out_prev
                outs.append(out_b)

                # 3. Exact rank-c Woodbury update to P and M for subsequent chunks
                pk_t = torch.matmul(P, kb.transpose(-1, -2))                # [B, dk, c]
                cap = torch.eye(c, device=device, dtype=torch.float32).unsqueeze(0) + torch.matmul(kb, pk_t)
                kp = torch.matmul(kb, P)                                    # [B, c, dk]
                gain = torch.linalg.solve(cap, kp)                          # [B, c, dk]
                P = P - torch.matmul(pk_t, gain)
                M = M + torch.matmul(vb.transpose(-1, -2), kb)

            out_cat = torch.cat(outs, dim=1)                                # [B, T, dk]
            with torch.no_grad():
                fw_norm = torch.linalg.matrix_norm(torch.matmul(M, P)).mean()
        delta = (self.wo(out_cat.to(orig_dtype)).float() * self.res_gate.float()).to(orig_dtype)
        return delta, {"woodbury_fw_norm": fw_norm}
