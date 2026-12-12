"""Phase 1 Contractive Steelman Repair Test of H14a (H14a-Contractive) at Scale-1 (19.7M).

Scale-1 falsified unconstrained H14a on non-contractive residual loops (974.1 -> 965.7 PPL,
unigram floor). This script executes a strict head-to-head contractive steelman test of
H14a-Contractive (explicit Banach contraction factor gamma in (0.5, 0.85), spectral-norm
bounding, Krasnoselskii-Mann Banach residual damping eta, per-step x_0 input injection,
and warm-started m-step phantom gradients) against explicit unrolled Hone-Full-BF16 on the
exact Scale-1 WikiText-103 benchmark (19.7M params, 1,200 steps, bs=64, seq_len=256).

Hard kill gate for promoting H14a-Contractive into Scale-2:
  1. Strictly beats the WikiText-103 unigram perplexity floor, AND
  2. Validation PPL <= Hone-Full-BF16 val_ppl + 1.5, AND
  3. Peak CUDA VRAM strictly lower than explicit unrolled Hone-Full-BF16.
Otherwise, H14a is recorded cleanly as FALSIFIED_EVEN_WITH_CONTRACTION.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.datasets import load_wikitext_bpe, make_synthetic_lm_streams
from benchmarks.train_ablation import _seed_all, train_lm_arm
from hone.config import HoneConfig, make_scale0_cpu_config, make_scale1_gpu_config
from hone.model import HoneModel


def compute_unigram_floor_ppl(train_tokens: np.ndarray, val_tokens: np.ndarray, vocab_size: int) -> float:
    """Compute exact unigram cross-entropy perplexity on val_tokens using train_tokens frequencies."""
    counts = np.bincount(train_tokens.astype(np.int64), minlength=vocab_size).astype(np.float64) + 1.0
    probs = counts / counts.sum()
    log_probs = np.log(probs)
    nll = -float(log_probs[val_tokens.astype(np.int64)].mean())
    return round(math.exp(min(nll, 20.0)), 4)


def estimate_jacobian_operator_2norm(
    fn: Callable[[torch.Tensor], torch.Tensor],
    z_star: torch.Tensor,
    power_iters: int = 15,
    seed: int = 1234,
) -> float:
    """Estimate operator 2-norm ||J||_2 = sqrt(lambda_max(J^T J)) via JVP/VJP power iteration.

    Iterates v <- (J^T J v) / ||J^T J v||_2 using exact reverse-over-reverse JVP
    (J v = d/du <J^T u, v>) paired with VJP (J^T (J v)) under the math SDPA backend,
    then returns sqrt(v^T J^T J v) = ||J v||_2.
    """
    z_in = z_star.detach().float().requires_grad_(True)
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        z_out = fn(z_in)
        if not z_out.requires_grad:
            return 0.0
        u_dummy = torch.zeros_like(z_out, requires_grad=True)
        jtu = torch.autograd.grad(z_out, z_in, grad_outputs=u_dummy, create_graph=True, allow_unused=True)[0]
        if jtu is None:
            return 0.0

        rng_g = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(z_in.shape, generator=rng_g, dtype=torch.float32).to(z_in.device)
        v = v / v.norm().clamp_min(1e-12)

        lam_est = 0.0
        for _ in range(max(1, int(power_iters))):
            jv = torch.autograd.grad(jtu, u_dummy, grad_outputs=v, retain_graph=True)[0].detach()
            jtjv = torch.autograd.grad(z_out, z_in, grad_outputs=jv, retain_graph=True)[0].detach()
            lam_est = float((v * jtjv).sum().clamp_min(0.0).item())
            w_norm = float(jtjv.norm().item())
            if w_norm < 1e-12:
                return 0.0
            v = jtjv / w_norm

        jv_final = torch.autograd.grad(jtu, u_dummy, grad_outputs=v, retain_graph=False)[0].detach()
        lam_final = float((jv_final * jv_final).sum().clamp_min(0.0).item())
    return math.sqrt(max(lam_final, lam_est))


def estimate_contractive_diagnostics(
    model: HoneModel,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    use_amp: bool,
    power_iters: int = 15,
) -> Dict[str, Any]:
    """Measure empirical contraction ratios q_k and Jacobian operator 2-norm ||dT/dz||_2."""
    model.eval()
    qs_mean: List[float] = []
    qs_last: List[float] = []
    r_ends: List[float] = []
    per_step_ratios: List[np.ndarray] = []

    with torch.no_grad():
        for x, _ in val_batches[:12]:
            with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, aux = model(x)
            if "mean_contraction_q" in aux:
                qs_mean.append(float(aux["mean_contraction_q"].item()))
                qs_last.append(float(aux["last_contraction_q"].item()))
                r_ends.append(float(aux["final_residual_norm"].item()))
                per_step_ratios.append(aux["contraction_ratios"].detach().cpu().float().numpy())

    # Power iteration on J^T J via JVP/VJP to estimate operator 2-norm ||J||_2 = sqrt(lambda_max(J^T J))
    x_probe = val_batches[0][0][:4]
    with torch.no_grad():
        x0 = model.tok_emb(x_probe)
        if model.cfg.use_sphere_norm:
            x0 = model.in_norm(x0)
        x0 = x0.float()
        cos, sin = model.core.rope.get_cos_sin(x0.shape[1], device=x0.device, dtype=torch.float32)
        z = torch.zeros_like(x0)
        for _ in range(model.cfg.k_max):
            z, _ = model.core._apply_contractive_step(z, x0, cos, sin)

    x0_det = x0.detach().float()
    sigma_op2 = estimate_jacobian_operator_2norm(
        lambda z_arg: model.core._apply_contractive_step(z_arg, x0_det, cos, sin)[0],
        z,
        power_iters=power_iters,
        seed=1234,
    )

    ratio_vec = [round(float(val), 4) for val in np.mean(per_step_ratios, axis=0)] if per_step_ratios else []
    return {
        "mean_contraction_q": round(float(np.mean(qs_mean)), 4) if qs_mean else None,
        "last_contraction_q": round(float(np.mean(qs_last)), 4) if qs_last else None,
        "contraction_ratios_per_step": ratio_vec,
        "final_residual_norm": round(float(np.mean(r_ends)), 5) if r_ends else None,
        "jacobian_operator_2norm_est": round(sigma_op2, 4),
    }


def build_phase1_arms(base_cfg: HoneConfig) -> List[Tuple[str, HoneConfig]]:
    """Return the 5 controlled Phase 1 arms: explicit unrolled ref + 3 contractive JFB + 1 unrolled control."""
    return [
        ("Hone-Full-BF16", base_cfg.clone(quant_mode="none")),
        (
            "H14a-Contractive-g065-m1",
            base_cfg.clone(
                quant_mode="none",
                contractive_implicit=True,
                contractive_gamma=0.65,
                contractive_damping=0.80,
                contractive_spectral_norm=True,
                contractive_spec_bound=2.5,
                phantom_grad_steps=1,
                contractive_unrolled=False,
            ),
        ),
        (
            "H14a-Contractive-g080-m1",
            base_cfg.clone(
                quant_mode="none",
                contractive_implicit=True,
                contractive_gamma=0.80,
                contractive_damping=0.80,
                contractive_spectral_norm=True,
                contractive_spec_bound=2.5,
                phantom_grad_steps=1,
                contractive_unrolled=False,
            ),
        ),
        (
            "H14a-Contractive-g080-m2",
            base_cfg.clone(
                quant_mode="none",
                contractive_implicit=True,
                contractive_gamma=0.80,
                contractive_damping=0.80,
                contractive_spectral_norm=True,
                contractive_spec_bound=2.5,
                phantom_grad_steps=2,
                contractive_unrolled=False,
            ),
        ),
        (
            "H14a-Contractive-g080-Unrolled",
            base_cfg.clone(
                quant_mode="none",
                contractive_implicit=True,
                contractive_gamma=0.80,
                contractive_damping=0.80,
                contractive_spectral_norm=True,
                contractive_spec_bound=2.5,
                phantom_grad_steps=1,
                contractive_unrolled=True,
            ),
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 H14a-Contractive Steelman Kill-Gate Suite")
    parser.add_argument("--scale", choices=["scale0", "scale1"], default="scale1")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="benchmarks/results_phase1_h14a_dec10.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.scale == "scale0":
        base_cfg = make_scale0_cpu_config(seed=args.seed)
        steps = args.steps or 60
        batch_size = args.batch_size or 16
        lr = args.lr or 3e-3
        train_ds, val_ds = make_synthetic_lm_streams(
            vocab_size=base_cfg.vocab_size,
            seq_len=base_cfg.max_seq_len,
            train_tokens=40000,
            val_tokens=8000,
            seed=args.seed,
        )
        dataset_meta: Dict[str, Any] = {
            "name": "synthetic_markov_lm",
            "train_sha256": train_ds.sha256,
            "val_sha256": val_ds.sha256,
        }
    else:
        base_cfg = make_scale1_gpu_config(seed=args.seed)
        steps = args.steps or 1200
        batch_size = args.batch_size or 64
        lr = args.lr or 6e-4
        train_ds, val_ds, dataset_meta = load_wikitext_bpe(
            vocab_size=base_cfg.vocab_size,
            seq_len=base_cfg.max_seq_len,
        )

    unigram_ppl = compute_unigram_floor_ppl(train_ds.tokens, val_ds.tokens, base_cfg.vocab_size)
    val_batches = val_ds.iter_eval_batches(batch_size=batch_size, max_batches=args.val_batches, device=device)

    t_start = time.perf_counter()
    results_arms: List[Dict[str, Any]] = []
    ref_ppl: float = float("inf")
    ref_vram: float = float("inf")

    for arm_name, arm_cfg in build_phase1_arms(base_cfg):
        _seed_all(args.seed)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        model, summary = train_lm_arm(
            arm_name=arm_name,
            kind="hone",
            cfg=arm_cfg,
            train_ds=train_ds,
            val_batches=val_batches,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            device=device,
            use_amp=use_amp,
        )
        if arm_cfg.contractive_implicit and isinstance(model, HoneModel):
            diag = estimate_contractive_diagnostics(model, val_batches, use_amp=use_amp)
            summary.update(diag)
            summary["contractive_gamma"] = arm_cfg.contractive_gamma
            summary["contractive_damping"] = arm_cfg.contractive_damping
            summary["phantom_grad_steps"] = arm_cfg.phantom_grad_steps
            summary["contractive_unrolled"] = arm_cfg.contractive_unrolled
        if arm_name == "Hone-Full-BF16":
            ref_ppl = float(summary["val_ppl"])
            ref_vram = float(summary["peak_cuda_mib"])
        results_arms.append(summary)
        print(
            f"[PHASE1] {arm_name:30s} val_ppl={summary['val_ppl']:8.3f} "
            f"vram={summary['peak_cuda_mib']:7.1f}MiB time={summary['train_time_s']:6.1f}s "
            f"q={summary.get('mean_contraction_q', 'n/a')} op2={summary.get('jacobian_operator_2norm_est', 'n/a')}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Evaluate strict Phase-1 kill gate on JFB arms (non-unrolled contractive_implicit arms)
    jfb_arms = [
        r for r in results_arms
        if r["arm"].startswith("H14a-Contractive") and (not r.get("contractive_unrolled", False))
    ]
    best_jfb = min(jfb_arms, key=lambda r: float(r["val_ppl"]))
    delta_ppl = round(float(best_jfb["val_ppl"]) - ref_ppl, 4)
    vram_ratio = round(float(best_jfb["peak_cuda_mib"]) / max(ref_vram, 1e-6), 4) if ref_vram > 0 else 1.0
    beats_unigram = float(best_jfb["val_ppl"]) < unigram_ppl * 0.5
    within_ppl_gate = delta_ppl <= 1.5
    lower_vram = (float(best_jfb["peak_cuda_mib"]) < ref_vram) if device.type == "cuda" else True
    promoted = bool(beats_unigram and within_ppl_gate and lower_vram)
    verdict = "PROMOTE_TO_SCALE2" if promoted else "FALSIFIED_EVEN_WITH_CONTRACTION"

    wall_s = round(time.perf_counter() - t_start, 2)
    payload: Dict[str, Any] = {
        "phase": "phase1_h14a_contractive_steelman",
        "scale": args.scale,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "steps": steps,
        "batch_size": batch_size,
        "seq_len": base_cfg.max_seq_len,
        "lr": lr,
        "seed": args.seed,
        "dataset": dataset_meta,
        "unigram_floor_ppl": unigram_ppl,
        "reference_arm": "Hone-Full-BF16",
        "reference_val_ppl": ref_ppl,
        "reference_peak_cuda_mib": ref_vram,
        "best_jfb_arm": best_jfb["arm"],
        "best_jfb_val_ppl": best_jfb["val_ppl"],
        "best_jfb_delta_ppl_vs_ref": delta_ppl,
        "best_jfb_vram_ratio_vs_ref": vram_ratio,
        "kill_gate": {
            "beats_unigram_floor": beats_unigram,
            "within_plus_1_5_ppl": within_ppl_gate,
            "strictly_lower_vram": lower_vram,
            "verdict": verdict,
        },
        "total_wall_time_s": wall_s,
        "estimated_h200_usd": round(wall_s * (5.0 / 3600.0), 4) if device.type == "cuda" else 0.0,
        "arms": results_arms,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2)
    out_path.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"[PHASE1 DONE] verdict={verdict} best={best_jfb['arm']} ppl={best_jfb['val_ppl']} (ref={ref_ppl}, delta={delta_ppl:+.3f}) vram_ratio={vram_ratio} wall={wall_s}s sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
