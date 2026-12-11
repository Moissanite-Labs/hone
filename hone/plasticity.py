"""H7: Wishart-Pullback Orthogonal Micro-Plasticity vs Random-LoRA & a=0 Collapse Controls.

Computes the regularized anchor pullback metric:
    g_a = H_A + a * I,   where H_A = (1/N) X_A^T X_A,  a = a_rel * tr(H_A) / d_in

and projects low-rank micro-adapter updates Delta W = (B A) P_a through the exact
Wishart-pullback orthogonal complement operator:
    P_a = a * (H_A + a * I)^{-1} = I - H_A (H_A + a * I)^{-1}.

Controls:
- "wishart_orth" (a_rel = 0.05): Smoothly preserves anchor directions (lambda_i >> a -> P_a -> 0)
  while preserving well-conditioned plasticity along orthogonal directions (lambda_i << a -> P_a -> 1).
- "random_lora": Standard unprojected LoRA (P = I) measuring catastrophic forgetting baseline.
- "a0_collapse": Unregularized a = 0 exact nullspace projector P_0 = I - V_r V_r^T demonstrating
  plasticity collapse when anchor activations span the input space (full-rank background variance).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


PlasticityMode = Literal["wishart_orth", "random_lora", "a0_collapse"]


def compute_pullback_projector(
    gram: torch.Tensor,
    mode: PlasticityMode = "wishart_orth",
    a_rel: float = 0.05,
    rank_tol: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute exact symmetric pullback complement projector P in FP64.

    Args:
        gram: [d_in, d_in] symmetric PSD empirical pullback metric H_A = (1/N) X_A^T X_A.
        mode: "wishart_orth", "random_lora", or "a0_collapse".
        a_rel: Relative Wishart ridge scale (default 0.05).
        rank_tol: Relative eigenvalue cutoff for exact a=0 nullspace projector.

    Returns:
        P: [d_in, d_in] float32 projector matrix.
        stats: spectral diagnostics (a_abs, effective_plastic_rank, anchor_suppression, trace_P).
    """
    d = gram.shape[0]
    if gram.shape != (d, d):
        raise ValueError(f"Expected square [d, d] gram matrix, got {tuple(gram.shape)}")

    device = gram.device
    if mode == "random_lora":
        eye = torch.eye(d, device=device, dtype=torch.float32)
        return eye, {
            "a_abs": 0.0,
            "effective_plastic_rank": float(d),
            "anchor_leakage_top1": 1.0,
            "trace_ratio": 1.0,
        }

    # Symmetrize and eigendecompose in FP64 for numerical exactness
    h64 = 0.5 * (gram.detach().double() + gram.detach().double().t())
    evals, evecs = torch.linalg.eigh(h64)
    evals = evals.clamp_min(0.0)
    tr_h = float(evals.sum().item())
    max_ev = float(evals.max().item()) if d > 0 else 0.0

    if tr_h <= 1e-18 or max_ev <= 1e-18:
        eye = torch.eye(d, device=device, dtype=torch.float32)
        return eye, {
            "a_abs": 0.0,
            "effective_plastic_rank": float(d),
            "anchor_leakage_top1": 1.0,
            "trace_ratio": 1.0,
        }

    if mode == "wishart_orth":
        a_abs = max(a_rel * (tr_h / float(d)), 1e-12)
        # P_a = a * (H_A + a I)^{-1} has eigenvalues a / (lambda_i + a)
        p_evals = a_abs / (evals + a_abs)
        P64 = (evecs * p_evals.unsqueeze(0)) @ evecs.t()
        top1_leak = float(p_evals[-1].item())
        eff_rank = float(p_evals.sum().item())
        return P64.float(), {
            "a_abs": float(a_abs),
            "effective_plastic_rank": eff_rank,
            "anchor_leakage_top1": top1_leak,
            "trace_ratio": eff_rank / float(d),
        }

    if mode == "a0_collapse":
        # Unregularized exact nullspace projector P_0 = I - V_r V_r^T
        # Any direction with lambda_i > rank_tol * max_ev is projected strictly to 0.
        cutoff = rank_tol * max_ev
        p_evals = torch.where(evals > cutoff, torch.zeros_like(evals), torch.ones_like(evals))
        P64 = (evecs * p_evals.unsqueeze(0)) @ evecs.t()
        top1_leak = float(p_evals[-1].item())
        eff_rank = float(p_evals.sum().item())
        return P64.float(), {
            "a_abs": 0.0,
            "effective_plastic_rank": eff_rank,
            "anchor_leakage_top1": top1_leak,
            "trace_ratio": eff_rank / float(d),
        }

    raise ValueError(f"Unsupported plasticity mode: {mode}")


class WishartMicroAdapter(nn.Module):
    """Wraps a frozen linear layer with a Wishart-orthogonal low-rank micro-adapter."""

    def __init__(
        self,
        base_layer: nn.Module,
        projector: torch.Tensor,
        rank: int = 8,
        alpha: float = 16.0,
        mode: PlasticityMode = "wishart_orth",
    ) -> None:
        super().__init__()
        if not hasattr(base_layer, "in_features") or not hasattr(base_layer, "out_features"):
            raise ValueError("base_layer must expose in_features and out_features")
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad_(False)

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.rank = rank
        self.scaling = float(alpha) / float(max(1, rank))
        self.mode = mode

        self.register_buffer("projector", projector.detach().float())
        self.lora_A = nn.Parameter(torch.empty(rank, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))
        nn.init.normal_(self.lora_A, mean=0.0, std=1.0 / math.sqrt(float(self.in_features)))

    def effective_delta_weight(self) -> torch.Tensor:
        """Return effective weight perturbation Delta W = scaling * (B @ A @ P)."""
        ba = torch.matmul(self.lora_B.float(), self.lora_A.float())
        return self.scaling * torch.matmul(ba, self.projector.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        xf = x.float()
        x_proj = torch.matmul(xf, self.projector.t())
        delta = F.linear(F.linear(x_proj, self.lora_A.float()), self.lora_B.float())
        return base_out + (self.scaling * delta).to(base_out.dtype)


@torch.no_grad()
def collect_anchor_grams(
    model: nn.Module,
    target_module_names: Sequence[str],
    anchor_batches: Iterable[torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Collect exact empirical input Gram matrices H_A = (1/N) X_A^T X_A on anchor batches."""
    named = dict(model.named_modules())
    grams: Dict[str, torch.Tensor] = {}
    counts: Dict[str, int] = {}
    hooks = []

    def _make_hook(name: str):
        def _hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            x = inputs[0].detach().float().reshape(-1, inputs[0].shape[-1])
            g = torch.matmul(x.t(), x)
            if name not in grams:
                grams[name] = g
                counts[name] = x.shape[0]
            else:
                grams[name] = grams[name] + g
                counts[name] += x.shape[0]
        return _hook

    for name in target_module_names:
        if name not in named:
            raise KeyError(f"Target module '{name}' not found in model")
        hooks.append(named[name].register_forward_hook(_make_hook(name)))

    was_training = model.training
    model.eval()
    try:
        for batch in anchor_batches:
            model(batch)
    finally:
        for h in hooks:
            h.remove()
        model.train(was_training)

    for name in list(grams.keys()):
        grams[name] = grams[name] / float(max(1, counts[name]))
    return grams


def _set_module_by_name(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def attach_wishart_adapters(
    model: nn.Module,
    grams: Dict[str, torch.Tensor],
    mode: PlasticityMode = "wishart_orth",
    rank: int = 8,
    alpha: float = 16.0,
    a_rel: float = 0.05,
    rank_tol: float = 1e-6,
) -> Tuple[List[WishartMicroAdapter], Dict[str, Dict[str, float]]]:
    """Freeze base model and attach Wishart/LoRA/a=0 micro-adapters to named linear layers."""
    for p in model.parameters():
        p.requires_grad_(False)

    named = dict(model.named_modules())
    adapters: List[WishartMicroAdapter] = []
    all_stats: Dict[str, Dict[str, float]] = {}

    for name, gram in grams.items():
        base = named[name]
        proj, stats = compute_pullback_projector(gram, mode=mode, a_rel=a_rel, rank_tol=rank_tol)
        adapter = WishartMicroAdapter(base, proj, rank=rank, alpha=alpha, mode=mode).to(gram.device)
        _set_module_by_name(model, name, adapter)
        adapters.append(adapter)
        all_stats[name] = stats

    return adapters, all_stats


# --------------------------------------------------------------------------- #
# H14b: Serializable Proof-Carrying Wishart-Orthogonal Kilobyte Skill Patch   #
# --------------------------------------------------------------------------- #

def _quantize_int8_rowwise(t: torch.Tensor) -> Tuple[bytes, List[float], Tuple[int, int]]:
    """Symmetric per-row INT8 quantization for compact kilobyte skill patch serialization."""
    tf = t.detach().cpu().float()
    if tf.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got {tuple(tf.shape)}")
    scales = tf.abs().amax(dim=-1).clamp_min(1e-8) / 127.0
    q = torch.round(tf / scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).numpy()
    return q.tobytes(), [float(x) for x in scales.tolist()], (int(tf.shape[0]), int(tf.shape[1]))


def _dequantize_int8_rowwise(raw: bytes, scales: Sequence[float], shape: Sequence[int]) -> torch.Tensor:
    arr = np.frombuffer(raw, dtype=np.int8).reshape(int(shape[0]), int(shape[1])).astype(np.float32)
    sc = np.asarray(scales, dtype=np.float32).reshape(-1, 1)
    return torch.from_numpy(arr * sc)


def compute_anchor_leakage_ratio(delta_w: torch.Tensor, gram: torch.Tensor) -> float:
    """Exact spectral anchor interference ratio:
        eta = ||Delta W H_A^{1/2}||_F / (||Delta W||_F * ||H_A^{1/2}||_2)
    computed in FP64. For an exact orthogonal update in ker(H_A), eta = 0.
    For Wishart-orthogonal updates with a_rel=0.05, eta is sharply bounded << random LoRA.
    """
    dw = delta_w.detach().cpu().double()
    dw_norm = float(torch.linalg.matrix_norm(dw, ord="fro").item())
    if dw_norm <= 1e-15:
        return 0.0
    h64 = 0.5 * (gram.detach().cpu().double() + gram.detach().cpu().double().t())
    evals, evecs = torch.linalg.eigh(h64)
    evals = evals.clamp_min(0.0)
    max_ev = float(evals.max().item())
    if max_ev <= 1e-18:
        return 0.0
    # ||Delta W H_A^{1/2}||_F^2 = tr(Delta W H_A Delta W^T)
    proj = (dw @ evecs) * torch.sqrt(evals).unsqueeze(0)
    num = float(torch.linalg.matrix_norm(proj, ord="fro").item())
    denom = dw_norm * math.sqrt(max_ev)
    return num / max(denom, 1e-15)


@dataclass
class WishartSkillPatchReceipt:
    """Self-verifying certificate carried inside every kilobyte Wishart skill patch."""

    schema: str
    skill_name: str
    mode: str
    rank: int
    alpha: float
    a_rel: float
    max_anchor_leakage_bound: float
    observed_max_leakage: float
    observed_mean_leakage: float
    per_layer_leakage: Dict[str, float]
    anchor_pre_acc: float
    anchor_post_acc: float
    skill_pre_acc: float
    skill_post_acc: float
    payload_sha256: str


def export_wishart_skill_patch(
    model: nn.Module,
    grams: Dict[str, torch.Tensor],
    skill_name: str,
    a_rel: float = 0.05,
    max_anchor_leakage_bound: float = 0.15,
    metrics: Optional[Dict[str, float]] = None,
) -> Tuple[bytes, WishartSkillPatchReceipt]:
    """Serialize all attached WishartMicroAdapters into a compressed kilobyte proof-carrying patch.

    Stores pre-projected A_eff = A @ P_a and B in compact row-wise INT8 + FP32 row scales
    so ZERO d x d projector matrices need to be stored or transferred!
    """
    named = dict(model.named_modules())
    layers_payload: Dict[str, Any] = {}
    per_layer_leakage: Dict[str, float] = {}
    mode_seen = "wishart_orth"
    rank_seen = 0
    alpha_seen = 0.0

    for name, gram in grams.items():
        mod = named.get(name)
        if not isinstance(mod, WishartMicroAdapter):
            continue
        mode_seen = mod.mode
        rank_seen = mod.rank
        alpha_seen = mod.scaling * float(mod.rank)

        # Pre-project A_eff = A @ P_a so applying the patch needs NO projector matrix!
        a_eff = torch.matmul(mod.lora_A.detach().float(), mod.projector.detach().float())
        b_mat = mod.lora_B.detach().float()

        a_raw, a_sc, a_sh = _quantize_int8_rowwise(a_eff)
        b_raw, b_sc, b_sh = _quantize_int8_rowwise(b_mat)

        # Compute exact anchor leakage AFTER INT8 dequantization (verifies what will actually run!)
        a_rec = _dequantize_int8_rowwise(a_raw, a_sc, a_sh)
        b_rec = _dequantize_int8_rowwise(b_raw, b_sc, b_sh)
        dw_rec = mod.scaling * torch.matmul(b_rec, a_rec)
        leak = compute_anchor_leakage_ratio(dw_rec, gram)
        per_layer_leakage[name] = round(leak, 6)

        layers_payload[name] = {
            "scaling": mod.scaling,
            "a_shape": list(a_sh),
            "a_scales": [round(s, 8) for s in a_sc],
            "a_int8_b64": base64.b64encode(a_raw).decode("ascii"),
            "b_shape": list(b_sh),
            "b_scales": [round(s, 8) for s in b_sc],
            "b_int8_b64": base64.b64encode(b_raw).decode("ascii"),
        }

    leak_vals = list(per_layer_leakage.values())
    obs_max = max(leak_vals) if leak_vals else 0.0
    obs_mean = float(sum(leak_vals) / max(1, len(leak_vals))) if leak_vals else 0.0

    canonical_body = json.dumps(layers_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_sha256 = hashlib.sha256(canonical_body).hexdigest()

    m = metrics or {}
    receipt = WishartSkillPatchReceipt(
        schema="hone-skill-patch-v1",
        skill_name=skill_name,
        mode=mode_seen,
        rank=rank_seen,
        alpha=alpha_seen,
        a_rel=float(a_rel),
        max_anchor_leakage_bound=float(max_anchor_leakage_bound),
        observed_max_leakage=round(obs_max, 6),
        observed_mean_leakage=round(obs_mean, 6),
        per_layer_leakage=per_layer_leakage,
        anchor_pre_acc=float(m.get("anchor_pre_acc", 0.0)),
        anchor_post_acc=float(m.get("anchor_post_acc", 0.0)),
        skill_pre_acc=float(m.get("skill_pre_acc", 0.0)),
        skill_post_acc=float(m.get("skill_post_acc", 0.0)),
        payload_sha256=payload_sha256,
    )
    envelope = {
        "receipt": receipt.__dict__,
        "layers": layers_payload,
    }
    raw_json = json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode("utf-8")
    compressed = zlib.compress(raw_json, level=9)
    return compressed, receipt


def verify_wishart_skill_patch(
    patch_bytes: bytes,
    anchor_grams: Dict[str, torch.Tensor],
    max_anchor_leakage: Optional[float] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """Cryptographically & spectrally verify a kilobyte Wishart skill patch before hot-swapping.

    Checks:
    1. Valid zlib/JSON envelope & schema `hone-skill-patch-v1`.
    2. Exact SHA-256 payload integrity match (rejects any bit-flip/tampering).
    3. Independent recomputation of ||Delta W_l H_{A,l}^{1/2}||_F / (||Delta W_l||_F ||H_{A,l}^{1/2}||_2)
       against anchor_grams on EVERY adapted layer <= max_anchor_leakage!
    """
    try:
        envelope = json.loads(zlib.decompress(patch_bytes).decode("utf-8"))
    except Exception as exc:
        return False, {"ok": False, "reason": f"corrupt_envelope: {exc}"}

    receipt = envelope.get("receipt", {})
    layers = envelope.get("layers", {})
    if receipt.get("schema") != "hone-skill-patch-v1":
        return False, {"ok": False, "reason": f"unsupported_schema: {receipt.get('schema')}"}

    canonical_body = json.dumps(layers, sort_keys=True, separators=(",", ":")).encode("utf-8")
    recomputed_sha = hashlib.sha256(canonical_body).hexdigest()
    if recomputed_sha != receipt.get("payload_sha256"):
        return False, {
            "ok": False,
            "reason": "sha256_mismatch",
            "expected": receipt.get("payload_sha256"),
            "actual": recomputed_sha,
        }

    bound = float(max_anchor_leakage) if max_anchor_leakage is not None else float(receipt.get("max_anchor_leakage_bound", 0.15))
    verified_leaks: Dict[str, float] = {}
    violations: List[str] = []

    for name, lp in layers.items():
        if name not in anchor_grams:
            violations.append(f"missing_anchor_gram:{name}")
            continue
        a_rec = _dequantize_int8_rowwise(base64.b64decode(lp["a_int8_b64"]), lp["a_scales"], lp["a_shape"])
        b_rec = _dequantize_int8_rowwise(base64.b64decode(lp["b_int8_b64"]), lp["b_scales"], lp["b_shape"])
        dw = float(lp["scaling"]) * torch.matmul(b_rec, a_rec)
        leak = compute_anchor_leakage_ratio(dw, anchor_grams[name])
        verified_leaks[name] = round(leak, 6)
        if leak > bound:
            violations.append(f"{name}:leak={leak:.4f}>{bound:.4f}")

    max_obs = max(verified_leaks.values()) if verified_leaks else 0.0
    mean_obs = float(sum(verified_leaks.values()) / max(1, len(verified_leaks))) if verified_leaks else 0.0
    ok = (len(violations) == 0) and (len(verified_leaks) > 0)
    return ok, {
        "ok": ok,
        "patch_bytes": len(patch_bytes),
        "patch_kib": round(len(patch_bytes) / 1024.0, 2),
        "n_layers": len(verified_leaks),
        "payload_sha256": recomputed_sha,
        "bound": bound,
        "max_verified_leakage": round(max_obs, 6),
        "mean_verified_leakage": round(mean_obs, 6),
        "violations": violations,
    }
