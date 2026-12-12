"""Rigorous Iso-Param & Iso-FLOP Ablation Harness for Hone (H1-H7).

Executes controlled head-to-head training & evaluation across:
  1. Baseline-Transformer      (Iso-param & iso-FLOP modern RMSNorm+RoPE+SwiGLU+GQA)
  2. Hone-Full-BF16            (H1 Memory + H2 GaugeSphere/KeyBias + H3/H4 Adaptive Depth + H5 Surprise MDL)
  3. Hone-Full-Quant           (Full H1..H6 with native 1.58-bit gauge-canonical Wishart ternary QAT)
  4. Null-H1-DenseFFN          (Replaces decoupled memory with exact iso-param dense SwiGLU FFN)
  5. Null-H2-NoGauge           (Disables SphereRMSNorm, GaugeSphereLinear, and KeyBiasGauge)
  6. Null-H3H4-FixedDepth      (Same shared refinement core at uniform fixed depth K=K_fixed)
  7. Null-H5-UniformCE         (Disables failure-boundary surprise reweighting: alpha=0.0)
  8. Null-H6-EuclideanQuant    (1.58-bit ternary QAT WITHOUT sphere gauge or Wishart curvature)
  9. Exp-H7-WishartPlasticity  (Post-hoc continual Skill-B adaptation on trained Hone-Full checkpoint:
                                Wishart-Orth a_rel=0.05 vs Random-LoRA null vs a=0 collapse control)
 10. Bench-C11-SRAM-CPU        (Real C11 1.60-bpw & 2.00-bpw SRAM LUT engine on exported trained weights
                                + multi-layer L3-exceeding bank benchmark)

Supports two scales:
  --scale scale0  : Tiny CPU-only smoke/verification run (d=64, <300 MiB RSS, <30s)
  --scale scale1  : Full ~19.8M-param cloud GPU ablation ladder on WikiText-103 + Suite B
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import resource
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn

from benchmarks.bench_c11_cpu import benchmark_exported_model_weights, run_bank_benchmark
from benchmarks.datasets import (
    AlgorithmicMultiTaskGenerator,
    TokenStreamDataset,
    load_wikitext_bpe,
    make_synthetic_lm_streams,
)
from hone.config import HoneConfig, make_scale0_cpu_config, make_scale1_gpu_config
from hone.memory import QuadraticKVAttentionControl, WoodburyContextCompiler
from hone.model import BaselineTransformer, HoneModel, compute_model_profile
from hone.objective import compute_hone_loss
from hone.plasticity import (
    attach_wishart_adapters,
    collect_anchor_grams,
    export_wishart_skill_patch,
    verify_wishart_skill_patch,
)
from hone.quant_sram import GaugeQuantLinear


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_ablation_arms(base_cfg: HoneConfig, include_layer2: bool = True, suite: str = "lm") -> List[Tuple[str, str, HoneConfig]]:
    """Return ordered list of (arm_name, model_kind, config) covering Baseline + H1..H6 nulls + H8/H11..H14 unlocks."""
    arms: List[Tuple[str, str, HoneConfig]] = [
        ("Baseline-Transformer", "baseline", base_cfg.clone(surprise_weight_alpha=0.0, ponder_loss_weight=0.0, contraction_loss_weight=0.0)),
        ("Hone-Full-BF16", "hone", base_cfg.clone(quant_mode="none")),
        ("Hone-Full-Ternary", "hone", base_cfg.clone(quant_mode="ternary", use_wishart_quant=True)),
        ("Null-H1-DenseFFN", "hone", base_cfg.clone(quant_mode="none", use_decoupled_memory=False, use_dense_ffn_null=True)),
        ("Null-H2-NoGauge", "hone", base_cfg.clone(quant_mode="none", gauge_mode="euclidean", use_sphere_norm=False, use_key_bias_gauge=False)),
        ("Null-H3H4-FixedDepth", "hone", base_cfg.clone(quant_mode="none", adaptive_depth=False, ponder_loss_weight=0.0)),
        ("Null-H5-UniformCE", "hone", base_cfg.clone(quant_mode="none", surprise_weight_alpha=0.0)),
        ("Null-H6-EuclideanTernary", "hone", base_cfg.clone(quant_mode="ternary", gauge_mode="euclidean", use_sphere_norm=False, use_key_bias_gauge=False, use_wishart_quant=False)),
    ]
    if include_layer2:
        arms.extend([
            ("Unlock-H11-Butterfly", "hone", base_cfg.clone(quant_mode="none", use_butterfly_linear=True, butterfly_stacks=2)),
            ("Unlock-H12-DeltaSparse", "hone", base_cfg.clone(quant_mode="none", delta_sparse_mode=True, delta_sparse_eps=0.05, delta_sparse_random_null=False)),
            ("Null-H12-RandomMask", "hone", base_cfg.clone(quant_mode="none", delta_sparse_mode=True, delta_sparse_eps=0.05, delta_sparse_random_null=True)),
            ("Unlock-H13-ProximalProj", "hone", base_cfg.clone(quant_mode="none", use_proximal_projection=True, proximal_constraint="typed_sphere", proximal_groups=4)),
            ("Unlock-H14-ImplicitAdjoint", "hone", base_cfg.clone(quant_mode="none", implicit_adjoint=True, phantom_grad_steps=1)),
        ])
        if suite == "algo":
            arms.append(
                ("Unlock-H8-WoodburyCtx", "hone", base_cfg.clone(quant_mode="none", use_woodbury_context=True, woodbury_key_dim=min(64, base_cfg.d_model), woodbury_ridge=0.25))
            )
    return arms


def _make_model(kind: str, cfg: HoneConfig, device: torch.device) -> nn.Module:
    _seed_all(cfg.seed)
    model: nn.Module = BaselineTransformer(cfg) if kind == "baseline" else HoneModel(cfg)
    return model.to(device)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(1.0, max(0.0, prog))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_lm(
    model: nn.Module,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    cfg: HoneConfig,
    use_amp: bool,
    early_exit_eval: bool = False,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    total_ce = 0.0
    total_steps = 0.0
    total_executed_steps = 0.0
    total_active_frac = 0.0
    active_per_step_acc: Optional[np.ndarray] = None
    total_prox_before = 0.0
    total_prox_after = 0.0
    n_prox = 0
    n_batches = 0
    for x, y in val_batches:
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(x, early_exit_eval=early_exit_eval)
            _, metrics = compute_hone_loss(logits, y, aux, cfg)
        total_ce += float(metrics["raw_ce"].item())
        total_steps += float(metrics["mean_steps"].item())
        exec_k = float(aux["executed_steps"].item()) if (aux is not None and "executed_steps" in aux) else float(metrics["mean_steps"].item())
        total_executed_steps += exec_k
        if "delta_active_mean" in aux:
            total_active_frac += float(aux["delta_active_mean"].item())
        if "delta_active_per_step" in aux:
            arr = aux["delta_active_per_step"].detach().cpu().float().numpy()
            active_per_step_acc = arr if active_per_step_acc is None else (active_per_step_acc + arr)
        if "prox_violation_after" in aux:
            total_prox_before += float(aux["prox_violation_before"].item())
            total_prox_after += float(aux["prox_violation_after"].item())
            n_prox += 1
        n_batches += 1
    model.train(was_training)
    mean_ce = total_ce / float(max(1, n_batches))
    exp_steps = round(total_steps / float(max(1, n_batches)), 4)
    exec_steps = round(total_executed_steps / float(max(1, n_batches)), 4)
    out: Dict[str, Any] = {
        "val_ce": round(mean_ce, 5),
        "val_ppl": round(math.exp(min(mean_ce, 20.0)), 4),
        "val_expected_steps": exp_steps,
        "val_mean_steps": exp_steps,
        "val_executed_steps": exec_steps,
    }
    if active_per_step_acc is not None:
        per_step = [round(float(v / float(max(1, n_batches))), 4) for v in active_per_step_acc]
        out["delta_active_per_step"] = per_step
        out["delta_active_mean"] = round(total_active_frac / float(max(1, n_batches)), 4)
        out["delta_active_decay_ratio"] = round(per_step[-1] / max(per_step[0], 1e-6), 4)
    if n_prox > 0:
        out["prox_violation_before"] = round(total_prox_before / float(n_prox), 6)
        out["prox_violation_after"] = round(total_prox_after / float(n_prox), 8)
    return out


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with zero decay on 1D/norm/sparse memory tables and 3x LR on sparse product-key memory slots."""
    decay_params: List[torch.nn.Parameter] = []
    nodecay_params: List[torch.nn.Parameter] = []
    sparse_mem_params: List[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "core.memory.values" in name or "core.memory.k1" in name or "core.memory.k2" in name:
            sparse_mem_params.append(p)
        elif p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    groups: List[Dict[str, Any]] = [
        {"params": decay_params, "weight_decay": weight_decay, "lr": lr, "lr_mult": 1.0},
        {"params": nodecay_params, "weight_decay": 0.0, "lr": lr, "lr_mult": 1.0},
    ]
    if sparse_mem_params:
        groups.append({"params": sparse_mem_params, "weight_decay": 0.0, "lr": lr * 3.0, "lr_mult": 3.0})
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def train_lm_arm(
    arm_name: str,
    kind: str,
    cfg: HoneConfig,
    train_ds: TokenStreamDataset,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
) -> Tuple[nn.Module, Dict[str, Any]]:
    model = _make_model(kind, cfg, device)
    profile = compute_model_profile(model, seq_len=cfg.max_seq_len)
    opt = _build_optimizer(model, lr=lr, weight_decay=0.05)

    rng = np.random.default_rng(cfg.seed + 1000)
    warmup = max(10, steps // 10)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    train_ce_tail: List[float] = []

    model.train()
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup, max_lr=lr, min_lr=lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        x, y = train_ds.sample_batch(batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(x)
            loss, metrics = compute_hone_loss(logits, y, aux, cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if isinstance(model, HoneModel) and cfg.gauge_mode == "sphere":
            model.retract_sphere_weights_()

        if step >= max(0, steps - 20):
            train_ce_tail.append(float(metrics["raw_ce"].item()))

    elapsed = time.perf_counter() - t0
    peak_cuda_mib = round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1) if device.type == "cuda" else 0.0
    val_std = eval_lm(model, val_batches, cfg, use_amp=use_amp, early_exit_eval=False)
    val_ee = eval_lm(model, val_batches, cfg, use_amp=use_amp, early_exit_eval=True) if (
        isinstance(model, HoneModel) and cfg.adaptive_depth
    ) else val_std

    executed_profile = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=val_std["val_executed_steps"])
    expected_profile = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=val_std["val_expected_steps"])
    ee_executed_profile = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=val_ee["val_executed_steps"])
    tok_processed = steps * batch_size * cfg.max_seq_len

    summary = {
        "arm": arm_name,
        "kind": kind,
        "total_params": profile["total_params"],
        "non_emb_params": profile["non_emb_params"],
        "executed_non_emb_flops_per_tok": executed_profile["non_emb_flops_per_tok"],
        "expected_depth_non_emb_flops_per_tok": expected_profile["non_emb_flops_per_tok"],
        "train_tokens": tok_processed,
        "train_time_s": round(elapsed, 2),
        "train_tok_per_s": round(tok_processed / max(elapsed, 1e-6), 1),
        "peak_cuda_mib": peak_cuda_mib,
        "train_ce_tail20": round(float(np.mean(train_ce_tail)), 5),
        "val_ce": val_std["val_ce"],
        "val_ppl": val_std["val_ppl"],
        "val_expected_steps": val_std["val_expected_steps"],
        "val_executed_steps": val_std["val_executed_steps"],
        "val_mean_steps": val_std["val_expected_steps"],
        "val_early_exit_ppl": val_ee["val_ppl"],
        "val_early_exit_expected_steps": val_ee["val_expected_steps"],
        "val_early_exit_executed_steps": val_ee["val_executed_steps"],
        "val_early_exit_executed_non_emb_flops_per_tok": ee_executed_profile["non_emb_flops_per_tok"],
        "val_early_exit_steps": val_ee["val_expected_steps"],
    }
    for extra_k in ("delta_active_per_step", "delta_active_mean", "delta_active_decay_ratio", "prox_violation_before", "prox_violation_after"):
        if extra_k in val_std:
            summary[extra_k] = val_std[extra_k]
    if cfg.delta_sparse_mode and "delta_active_mean" in val_std:
        summary["delta_sparse_implied_core_flops_per_tok"] = int(
            round(executed_profile["non_emb_flops_per_tok"] * float(val_std["delta_active_mean"]))
        )
    return model, summary


@torch.no_grad()
def eval_algorithmic(
    model: nn.Module,
    gen: AlgorithmicMultiTaskGenerator,
    cfg: HoneConfig,
    n_batches: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    skill_b: bool = False,
    seed: int = 9999,
) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)

    # Track per-task-id accuracy and halting steps
    names = {
        1: "B1_mod_easy_1hop",
        2: "B1_mod_hard_3_4hop",
        3: "B2_mem_1hop",
        4: "B2_mem_3hop",
        5: "B3_fact_kb_512",
        6: "SkillB_new",
    }
    correct: Dict[int, int] = {k: 0 for k in names}
    total: Dict[int, int] = {k: 0 for k in names}
    steps_sum: Dict[int, float] = {k: 0.0 for k in names}
    executed_steps_sum = 0.0
    ce_sum = 0.0

    for _ in range(n_batches):
        batch = gen.sample_skillb_batch(batch_size, rng, device) if skill_b else gen.sample_anchor_batch(batch_size, rng, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(batch.input_ids)
            _, metrics = compute_hone_loss(logits, batch.targets, aux, cfg)
        ce_sum += float(metrics["raw_ce"].item())
        executed_steps_sum += float(aux["executed_steps"].item()) if (aux is not None and "executed_steps" in aux) else float(metrics["mean_steps"].item())

        B = batch.input_ids.shape[0]
        ar = torch.arange(B, device=device)
        ans_logits = logits[ar, batch.answer_pos]      # [B, V]
        preds = ans_logits.argmax(dim=-1)
        golds = batch.targets[ar, batch.answer_pos]
        exp_steps = aux["expected_steps"][ar, batch.answer_pos].float()

        for i in range(B):
            tid = int(batch.task_ids[i].item())
            total[tid] += 1
            correct[tid] += int(preds[i].item() == golds[i].item())
            steps_sum[tid] += float(exp_steps[i].item())

    model.train(was_training)
    per_task: Dict[str, Dict[str, float]] = {}
    tot_c = 0
    tot_n = 0
    for tid, label in names.items():
        if total[tid] > 0:
            per_task[label] = {
                "acc": round(correct[tid] / float(total[tid]), 4),
                "mean_steps": round(steps_sum[tid] / float(total[tid]), 4),
                "n": total[tid],
            }
            tot_c += correct[tid]
            tot_n += total[tid]

    return {
        "overall_acc": round(tot_c / float(max(1, tot_n)), 4),
        "val_ce": round(ce_sum / float(max(1, n_batches)), 5),
        "executed_steps": round(executed_steps_sum / float(max(1, n_batches)), 4),
        "per_task": per_task,
    }


def train_algorithmic_arm(
    arm_name: str,
    kind: str,
    cfg: HoneConfig,
    gen: AlgorithmicMultiTaskGenerator,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    eval_batches: int = 16,
) -> Tuple[nn.Module, Dict[str, Any]]:
    model = _make_model(kind, cfg, device)
    profile = compute_model_profile(model, seq_len=cfg.max_seq_len)
    opt = _build_optimizer(model, lr=lr, weight_decay=0.02)

    rng = np.random.default_rng(cfg.seed + 2000)
    warmup = max(10, steps // 10)
    t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup, max_lr=lr, min_lr=lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        batch = gen.sample_anchor_batch(batch_size, rng, device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(batch.input_ids)
            loss, _ = compute_hone_loss(logits, batch.targets, aux, cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if isinstance(model, HoneModel) and cfg.gauge_mode == "sphere":
            model.retract_sphere_weights_()

    elapsed = time.perf_counter() - t0
    ev = eval_algorithmic(model, gen, cfg, n_batches=eval_batches, batch_size=batch_size, device=device, use_amp=use_amp)

    # Expected ACT halt depth vs actual executed dense steps (early_exit_eval=False executes all configured steps)
    all_steps = [v["mean_steps"] for v in ev["per_task"].values()]
    expected_k = float(np.mean(all_steps)) if all_steps else float(cfg.k_fixed)
    executed_k = float(ev["executed_steps"])
    expected_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=expected_k)
    executed_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=executed_k)

    # Facts-per-GFLOP metric for H1 evaluation (512 static KB facts), computed from executed FLOPs
    fact_acc = ev["per_task"].get("B3_fact_kb_512", {}).get("acc", 0.0)
    exec_gflops_per_tok = executed_prof["non_emb_flops_per_tok"] / 1e9
    exp_gflops_per_tok = expected_prof["non_emb_flops_per_tok"] / 1e9
    facts_per_executed_gflop = (fact_acc * 512.0) / max(exec_gflops_per_tok, 1e-6)
    facts_per_expected_depth_gflop = (fact_acc * 512.0) / max(exp_gflops_per_tok, 1e-6)

    # Adaptive depth differential (hard 3-4hop vs easy 1-hop) for H4
    k_easy = ev["per_task"].get("B1_mod_easy_1hop", {}).get("mean_steps", expected_k)
    k_hard = ev["per_task"].get("B1_mod_hard_3_4hop", {}).get("mean_steps", expected_k)

    summary = {
        "arm": arm_name,
        "kind": kind,
        "total_params": profile["total_params"],
        "expected_mean_steps": round(expected_k, 4),
        "executed_steps": round(executed_k, 4),
        "executed_non_emb_flops_per_tok": executed_prof["non_emb_flops_per_tok"],
        "expected_depth_non_emb_flops_per_tok": expected_prof["non_emb_flops_per_tok"],
        "train_time_s": round(elapsed, 2),
        "overall_acc": ev["overall_acc"],
        "val_ce": ev["val_ce"],
        "per_task": ev["per_task"],
        "facts_per_executed_gflop": round(facts_per_executed_gflop, 1),
        "facts_per_expected_depth_gflop": round(facts_per_expected_depth_gflop, 1),
        "adaptive_step_delta_hard_minus_easy": round(k_hard - k_easy, 4),
    }
    return model, summary


def _tamper_patch_payload_b64(patch_bytes: bytes) -> bytes:
    """Decompress a skill patch, flip one base64 char inside a layer payload, and re-compress cleanly."""
    env = json.loads(zlib.decompress(patch_bytes).decode("utf-8"))
    layers = env["layers"]
    first_key = next(iter(layers.keys()))
    b64 = layers[first_key]["a_int8_b64"]
    # Pick a non-padding character and replace it with a distinct valid base64 character
    idx = 0
    orig = b64[idx]
    repl = "B" if orig != "B" else "C"
    layers[first_key]["a_int8_b64"] = repl + b64[1:]
    raw_json = json.dumps(env, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return zlib.compress(raw_json, level=9)


def run_h7_plasticity_experiment(
    anchor_model: nn.Module,
    gen: AlgorithmicMultiTaskGenerator,
    cfg: HoneConfig,
    adapt_steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    lr_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """H7 controlled ablation: Wishart-Orth vs matched-spectrum random-orth vs Random-LoRA vs a=0 zero-projector."""
    pre_anchor = eval_algorithmic(anchor_model, gen, cfg, n_batches=12, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=False, seed=7777)
    pre_skillb = eval_algorithmic(anchor_model, gen, cfg, n_batches=12, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=True, seed=8888)

    # Target all attention & FFN linear layers in core blocks
    target_names: List[str] = []
    for name, mod in anchor_model.named_modules():
        if name.startswith("core.blocks.") and hasattr(mod, "in_features") and hasattr(mod, "out_features"):
            if isinstance(mod, nn.Linear) or hasattr(mod, "gauge_mode"):
                target_names.append(name)

    # Collect empirical anchor pullback Gram matrices H_A = (1/N) X_A^T X_A
    rng_cal = np.random.default_rng(31415)
    cal_batches = [gen.sample_anchor_batch(batch_size, rng_cal, device).input_ids for _ in range(16)]
    grams = collect_anchor_grams(anchor_model, target_names, cal_batches)

    lrs_to_try = [float(x) for x in lr_grid] if lr_grid else [float(lr)]
    modes_out: Dict[str, Any] = {
        "pre_adapt_anchor_acc": pre_anchor["overall_acc"],
        "pre_adapt_anchor_ce": pre_anchor["val_ce"],
        "pre_adapt_skillb_acc": pre_skillb["overall_acc"],
        "n_adapted_layers": len(target_names),
        "lr_grid": lrs_to_try,
        "arms": {},
    }

    for mode in ("wishart_orth", "random_orth_matched", "random_lora", "a0_collapse"):
        best_arm_result: Optional[Dict[str, Any]] = None
        lr_sweep_records: List[Dict[str, Any]] = []

        for trial_lr in lrs_to_try:
            m_copy = copy.deepcopy(anchor_model).to(device)
            adapters, proj_stats = attach_wishart_adapters(
                m_copy,
                grams,
                mode=mode,  # type: ignore[arg-type]
                rank=cfg.plasticity_rank,
                alpha=float(cfg.plasticity_rank * 2),
                a_rel=cfg.wishart_a_rel,
                seed=cfg.seed,
            )
            trainable = [p for p in m_copy.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=trial_lr, weight_decay=0.0)
            rng_tr = np.random.default_rng(cfg.seed + 5000)

            m_copy.train()
            for _ in range(adapt_steps):
                batch = gen.sample_skillb_batch(batch_size, rng_tr, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits, aux = m_copy(batch.input_ids)
                    loss, _ = compute_hone_loss(logits, batch.targets, aux, cfg.clone(ponder_loss_weight=0.0, contraction_loss_weight=0.0))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()

            post_anchor = eval_algorithmic(m_copy, gen, cfg, n_batches=12, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=False, seed=7777)
            post_skillb = eval_algorithmic(m_copy, gen, cfg, n_batches=12, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=True, seed=8888)

            anchor_drop = round(pre_anchor["overall_acc"] - post_anchor["overall_acc"], 4)
            anchor_ce_drift = round(post_anchor["val_ce"] - pre_anchor["val_ce"], 5)
            skillb_gain = round(post_skillb["overall_acc"] - pre_skillb["overall_acc"], 4)
            mean_eff_rank = float(np.mean([s["effective_plastic_rank"] for s in proj_stats.values()]))
            mean_trace_ratio = float(np.mean([s["trace_ratio"] for s in proj_stats.values()]))

            # H14b: Export & independently verify kilobyte skill patch
            patch_bytes, receipt = export_wishart_skill_patch(
                m_copy,
                grams,
                skill_name=f"skillb_{mode}",
                a_rel=cfg.wishart_a_rel,
                max_anchor_leakage_bound=0.12,
                metrics={
                    "anchor_pre_acc": pre_anchor["overall_acc"],
                    "anchor_post_acc": post_anchor["overall_acc"],
                    "skill_pre_acc": pre_skillb["overall_acc"],
                    "skill_post_acc": post_skillb["overall_acc"],
                },
            )
            ok_ver, ver_info = verify_wishart_skill_patch(patch_bytes, grams, max_anchor_leakage=0.12)
            # Exercise SHA-256 check directly by re-compressing a valid JSON envelope with one mutated payload char
            tampered_bytes = _tamper_patch_payload_b64(patch_bytes)
            tamper_ok, tamper_info = verify_wishart_skill_patch(tampered_bytes, grams, max_anchor_leakage=0.12)
            tamper_sha_rejected = (not tamper_ok) and (tamper_info.get("reason") == "sha256_mismatch")

            rec: Dict[str, Any] = {
                "lr": trial_lr,
                "post_anchor_acc": post_anchor["overall_acc"],
                "post_anchor_ce": post_anchor["val_ce"],
                "anchor_forgetting_acc_drop": anchor_drop,
                "anchor_ce_drift": anchor_ce_drift,
                "post_skillb_acc": post_skillb["overall_acc"],
                "skillb_acc_gain": skillb_gain,
                "mean_effective_plastic_rank": round(mean_eff_rank, 2),
                "mean_trace_ratio": round(mean_trace_ratio, 4),
                "adapter_params": sum(p.numel() for p in trainable),
                "h14_patch_bytes": len(patch_bytes),
                "h14_patch_kib": round(len(patch_bytes) / 1024.0, 2),
                "h14_patch_verified": ok_ver,
                "h14_all_zero_patch": bool(ver_info.get("all_zero_patch", False)),
                "h14_patch_max_leakage": ver_info.get("max_verified_leakage", -1.0),
                "h14_patch_mean_leakage": ver_info.get("mean_verified_leakage", -1.0),
                "h14_tamper_rejected": tamper_sha_rejected,
                "h14_tamper_reason": tamper_info.get("reason", ""),
                "h14_patch_sha256": receipt.payload_sha256[:16],
            }
            lr_sweep_records.append({
                "lr": trial_lr,
                "post_anchor_acc": rec["post_anchor_acc"],
                "post_skillb_acc": rec["post_skillb_acc"],
                "anchor_forgetting_acc_drop": rec["anchor_forgetting_acc_drop"],
            })
            if best_arm_result is None or rec["post_skillb_acc"] > best_arm_result["post_skillb_acc"]:
                best_arm_result = rec
            del m_copy, adapters

        if best_arm_result is not None:
            if len(lrs_to_try) > 1:
                best_arm_result["lr_sweep"] = lr_sweep_records
            modes_out["arms"][mode] = best_arm_result

    return modes_out


def run_h8_woodbury_scaling_benchmark(
    device: torch.device,
    key_dim: int = 64,
    val_dim: int = 64,
    seq_lens: Optional[List[int]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """H8 standalone scaling benchmark: Closed-form Woodbury fast-weight compiler vs Quadratic KV Attention."""
    torch.manual_seed(seed)
    lens = seq_lens or [16, 32, 64, 128, 256, 512]
    compiler = WoodburyContextCompiler(key_dim=key_dim, val_dim=val_dim, ridge=0.05).to(device)
    kv_ctrl = QuadraticKVAttentionControl(temperature=16.0).to(device)
    rows: List[Dict[str, Any]] = []

    for L in lens:
        B = 8
        # Random nearly-orthogonal spherical keys & distinct unit-norm value vectors
        k_doc = torch.randn(B, L, key_dim, device=device, dtype=torch.float32)
        v_doc = torch.nn.functional.normalize(torch.randn(B, L, val_dim, device=device, dtype=torch.float32), p=2, dim=-1)
        # Query all L document keys (exact associative lookup)
        q = k_doc

        # Exact algebraic equivalence check: closed-form vs incremental rank-8 Woodbury
        dt_cf = compiler.compile_closed_form(k_doc, v_doc)
        dt_inc = compiler.compile_incremental_woodbury(k_doc, v_doc, chunk_size=8)
        inc_err = float((dt_cf - dt_inc).abs().max().item())

        # Measure query accuracy (nearest-neighbor cosine match among L stored values) & timing
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(20):
            out_wb = compiler.query(dt_cf, q)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wb_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

        t1 = time.perf_counter()
        for _ in range(20):
            out_kv = kv_ctrl.query(k_doc, v_doc, q)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        kv_ms = (time.perf_counter() - t1) * 1000.0 / 20.0

        # Cosine recall accuracy: argmax_j <out_i, v_j> == i
        def _recall_acc(out_t: torch.Tensor) -> float:
            o_n = torch.nn.functional.normalize(out_t.float(), p=2, dim=-1)
            sim = torch.matmul(o_n, v_doc.transpose(-1, -2))  # [B, L, L]
            preds = sim.argmax(dim=-1)
            gold = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
            return float((preds == gold).float().mean().item())

        wb_bytes = compiler.compiled_state_bytes(dtype_bytes=2)
        kv_bytes = kv_ctrl.kv_cache_bytes(L, key_dim, val_dim, dtype_bytes=2)
        wb_flops = compiler.query_flops_per_token()
        kv_flops = kv_ctrl.query_flops_per_token(L, key_dim, val_dim)

        rows.append({
            "context_len": L,
            "woodbury_recall_acc": round(_recall_acc(out_wb), 4),
            "quadratic_kv_recall_acc": round(_recall_acc(out_kv), 4),
            "woodbury_vs_incremental_max_err": round(inc_err, 8),
            "woodbury_state_bytes_fp16": wb_bytes,
            "kv_cache_bytes_fp16": kv_bytes,
            "state_compression_ratio": round(kv_bytes / float(max(1, wb_bytes)), 3),
            "woodbury_query_flops_per_tok": wb_flops,
            "kv_query_flops_per_tok": kv_flops,
            "query_flop_ratio_kv_over_wb": round(kv_flops / float(max(1, wb_flops)), 3),
            "woodbury_query_ms": round(wb_ms, 4),
            "kv_query_ms": round(kv_ms, 4),
        })

    return {
        "key_dim": key_dim,
        "val_dim": val_dim,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Hone H1-H7 Controlled Ablation Ladder")
    parser.add_argument("--scale", choices=["scale0", "scale1"], default="scale0")
    parser.add_argument("--only-suite", choices=["all", "lm", "algo_plus", "h7_h8_c11"], default="all",
                        help="Run all suites, LM only, algo_plus, or fast h7_h8_c11 completion (Hone-Full-BF16 + H8 + H7/H14b + Suite C)")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--lm-steps", type=int, default=0, help="Override LM steps (0=scale default)")
    parser.add_argument("--algo-steps", type=int, default=0, help="Override Suite-B steps (0=scale default)")
    parser.add_argument("--h7-steps", type=int, default=0, help="Override H7 plasticity steps (0=scale default)")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--offline-synthetic", action="store_true", help="Use offline synthetic LM (scale0 default)")
    parser.add_argument("--out-json", type=str, default="hone_ablation_results.json")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = (device.type == "cuda")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.scale == "scale0":
        base_lm_cfg = make_scale0_cpu_config(seed=args.seed)
        base_algo_cfg = make_scale0_cpu_config(vocab_size=256, max_seq_len=64, seed=args.seed)
        lm_steps = args.lm_steps or 30
        algo_steps = args.algo_steps or 40
        h7_steps = args.h7_steps or 25
        batch_size = args.batch_size or 16
        use_synthetic_lm = True
        c11_cfg = dict(n_mats=8, M=256, K=128, passes=20)
    else:
        base_lm_cfg = make_scale1_gpu_config(seed=args.seed)
        # Scale-1 Suite-B uses compact vocab=256 and seq_len=64 with ~18M params
        base_algo_cfg = make_scale1_gpu_config(vocab_size=256, max_seq_len=64, seed=args.seed)
        lm_steps = args.lm_steps or 1200
        algo_steps = args.algo_steps or 1600
        h7_steps = args.h7_steps or 300
        batch_size = args.batch_size or 64
        use_synthetic_lm = args.offline_synthetic
        c11_cfg = dict(n_mats=48, M=1024, K=512, passes=25)

    t_global = time.perf_counter()
    report: Dict[str, Any] = {
        "scale": args.scale,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "seed": args.seed,
        "lm_steps": lm_steps,
        "algo_steps": algo_steps,
        "h7_steps": h7_steps,
        "batch_size": batch_size,
        "lr": args.lr,
        "suite_a_lm": {"arms": []},
        "suite_b_algo": {"arms": []},
        "suite_h7_plasticity": {},
        "suite_h8_woodbury_scaling": {},
        "suite_c_c11_cpu": {},
    }

    quant_trained_model: Optional[nn.Module] = None
    quant_checkpoint_source: str = "none"
    post_hoc_tern_meta: Dict[str, Any] = {}
    if args.only_suite != "h7_h8_c11":
        # 1. Load Suite A LM dataset (needed for 'all', 'lm', and fixed-H14a verification inside 'algo_plus')
        if use_synthetic_lm:
            train_ds, val_ds = make_synthetic_lm_streams(
                vocab_size=base_lm_cfg.vocab_size, seq_len=base_lm_cfg.max_seq_len, seed=args.seed
            )
            report["suite_a_lm"]["dataset_info"] = {
                "dataset": "synthetic_scale0_markov_copy",
                "vocab_size": base_lm_cfg.vocab_size,
                "train_tokens": train_ds.n_tokens,
                "val_tokens": val_ds.n_tokens,
                "val_sha256": val_ds.sha256,
            }
        else:
            train_ds, val_ds, ds_info = load_wikitext_bpe(
                vocab_size=base_lm_cfg.vocab_size, seq_len=base_lm_cfg.max_seq_len
            )
            report["suite_a_lm"]["dataset_info"] = ds_info

        val_batches = val_ds.iter_eval_batches(
            batch_size=min(batch_size, 32), max_batches=32 if args.scale == "scale1" else 4, device=device
        )

        lm_arms_all = build_ablation_arms(base_lm_cfg, include_layer2=True, suite="lm")
        if args.only_suite == "algo_plus":
            # Verify fixed H14a JFB (with zeroth-order Neumann input bypass, m=2) on Suite A LM in ~75s!
            lm_arms_run = [
                ("Unlock-H14-ImplicitAdjoint-v2", "hone", base_lm_cfg.clone(quant_mode="none", implicit_adjoint=True, phantom_grad_steps=2)),
            ]
        else:
            lm_arms_run = lm_arms_all

        print(f"[Hone] Starting Suite A LM ({args.scale}, mode={args.only_suite}, device={device}, steps={lm_steps})", flush=True)
        for arm_name, kind, cfg in lm_arms_run:
            t_arm = time.perf_counter()
            model, res = train_lm_arm(
                arm_name, kind, cfg, train_ds, val_batches,
                steps=lm_steps, batch_size=batch_size, lr=args.lr, device=device, use_amp=use_amp,
            )
            report["suite_a_lm"]["arms"].append(res)
            print(
                f"  [LM] {arm_name:29s} | params={res['total_params']:,} "
                f"| exec_flops={res['executed_non_emb_flops_per_tok']/1e6:5.1f}M "
                f"| exp_flops={res['expected_depth_non_emb_flops_per_tok']/1e6:5.1f}M "
                f"| val_ppl={res['val_ppl']:8.3f} | K_exp={res['val_expected_steps']:.2f} "
                f"| K_exec={res['val_executed_steps']:.1f} | vram={res['peak_cuda_mib']:.0f}M | {time.perf_counter()-t_arm:.1f}s",
                flush=True,
            )
            if arm_name == "Hone-Full-Ternary":
                quant_trained_model = model.cpu()
                quant_checkpoint_source = "trained_hone_full_ternary_lm"
            else:
                del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    if args.only_suite == "lm":
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("=== HONE_RESULT_JSON_BEGIN ===")
        print(json.dumps(report))
        print("=== HONE_RESULT_JSON_END ===", flush=True)
        return

    # 2. Suite B Algorithmic Multi-Step Reasoning & Associative Memory
    algo_bs = batch_size * 2 if args.scale == "scale1" else batch_size
    print(f"[Hone] Starting Suite B Algorithmic ({args.scale}, mode={args.only_suite}, steps={algo_steps}, bs={algo_bs})", flush=True)
    gen = AlgorithmicMultiTaskGenerator(seq_len=base_algo_cfg.max_seq_len, kb_seed=1337)
    anchor_model_for_h7: Optional[nn.Module] = None

    algo_arms_all = build_ablation_arms(base_algo_cfg, include_layer2=True, suite="algo")
    if args.only_suite == "h7_h8_c11":
        algo_arms_run = [a for a in algo_arms_all if a[0] in ("Hone-Full-BF16", "Unlock-H8-WoodburyCtx")]
    else:
        algo_arms_run = algo_arms_all

    for arm_name, kind, cfg in algo_arms_run:
        if arm_name == "Unlock-H14-ImplicitAdjoint":
            cfg = cfg.clone(phantom_grad_steps=2)
        t_arm = time.perf_counter()
        model, res = train_algorithmic_arm(
            arm_name, kind, cfg, gen,
            steps=algo_steps, batch_size=algo_bs, lr=args.lr, device=device, use_amp=use_amp,
            eval_batches=20 if args.scale == "scale1" else 4,
        )
        report["suite_b_algo"]["arms"].append(res)
        b1_e = res["per_task"].get("B1_mod_easy_1hop", {}).get("acc", 0.0)
        b1_h = res["per_task"].get("B1_mod_hard_3_4hop", {}).get("acc", 0.0)
        b2_1 = res["per_task"].get("B2_mem_1hop", {}).get("acc", 0.0)
        b2_3 = res["per_task"].get("B2_mem_3hop", {}).get("acc", 0.0)
        b3_f = res["per_task"].get("B3_fact_kb_512", {}).get("acc", 0.0)
        print(
            f"  [ALGO] {arm_name:26s} | acc={res['overall_acc']:.3f} | B1_easy={b1_e:.3f} | B1_hard={b1_h:.3f} "
            f"| B2_1hop={b2_1:.3f} | B2_3hop={b2_3:.3f} | B3_fact={b3_f:.3f} "
            f"| dK={res['adaptive_step_delta_hard_minus_easy']:+.2f} | {time.perf_counter()-t_arm:.1f}s",
            flush=True,
        )
        if arm_name == "Hone-Full-BF16":
            anchor_model_for_h7 = model
        elif arm_name == "Hone-Full-Ternary" and quant_trained_model is None:
            quant_trained_model = model.cpu()
            quant_checkpoint_source = "trained_hone_full_ternary_algo"
        else:
            del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Suite H7 Wishart-Pullback Orthogonal Micro-Plasticity + H14b Proof-Carrying Kilobyte Skill Patch
    if anchor_model_for_h7 is not None:
        print(f"[Hone] Starting H7+H14b Wishart-Pullback Plasticity & Proof-Carrying Patch ({h7_steps} adapt steps)", flush=True)
        h7_res = run_h7_plasticity_experiment(
            anchor_model_for_h7, gen, base_algo_cfg,
            adapt_steps=h7_steps, batch_size=algo_bs, lr=args.lr * 1.5, device=device, use_amp=use_amp,
        )
        report["suite_h7_plasticity"] = h7_res
        for mode_name, mres in h7_res["arms"].items():
            print(
                f"  [H7+H14b] {mode_name:14s} | anchor_drop={mres['anchor_forgetting_acc_drop']:+.4f} "
                f"| skillB_gain={mres['skillb_acc_gain']:+.4f} | patch={mres['h14_patch_kib']:.1f}KiB "
                f"| verified={mres['h14_patch_verified']} | leak={mres['h14_patch_max_leakage']:.4f}",
                flush=True,
            )
        if quant_trained_model is None:
            # Fallback when running --only-suite h7_h8_c11 without a QAT Hone-Full-Ternary run:
            # explicitly record Suite-B accuracy BEFORE and AFTER post-hoc ternarisation of the BF16 anchor.
            eval_n = 12 if args.scale == "scale1" else 4
            pre_tern = eval_algorithmic(
                anchor_model_for_h7, gen, base_algo_cfg, n_batches=eval_n, batch_size=algo_bs,
                device=device, use_amp=use_amp, skill_b=False, seed=7777,
            )
            quant_trained_model = anchor_model_for_h7.cpu()
            for mod in quant_trained_model.modules():
                if isinstance(mod, GaugeQuantLinear) and mod.quant_mode == "none":
                    mod.quant_mode = "ternary"
            post_tern = eval_algorithmic(
                quant_trained_model, gen, base_algo_cfg, n_batches=eval_n, batch_size=algo_bs,
                device=torch.device("cpu"), use_amp=False, skill_b=False, seed=7777,
            )
            quant_checkpoint_source = "post_hoc_ternarised_bf16_suite_b_anchor"
            post_hoc_tern_meta = {
                "pre_ternarisation_suite_b_acc": pre_tern["overall_acc"],
                "post_ternarisation_suite_b_acc": post_tern["overall_acc"],
            }
        else:
            del anchor_model_for_h7
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3b. Suite H8 Woodbury Context Compiler vs Quadratic KV Attention Scaling Sweep
    print("[Hone] Starting H8 Woodbury Fast-Weight Context Compiler Scaling Sweep", flush=True)
    h8_lens = [16, 32, 64, 128, 256, 512] if args.scale == "scale1" else [16, 32, 64]
    report["suite_h8_woodbury_scaling"] = run_h8_woodbury_scaling_benchmark(
        device=device, key_dim=64, val_dim=64, seq_lens=h8_lens, seed=args.seed
    )
    for row in report["suite_h8_woodbury_scaling"]["rows"]:
        print(
            f"  [H8] L={row['context_len']:3d} | wb_acc={row['woodbury_recall_acc']:.3f} | kv_acc={row['quadratic_kv_recall_acc']:.3f} "
            f"| state_comp={row['state_compression_ratio']:.2f}x | flop_ratio={row['query_flop_ratio_kv_over_wb']:.2f}x",
            flush=True,
        )

    # 4. Suite C C11 SRAM-Resident CPU Inference Benchmark (exported weights + multi-layer bank)
    print(f"[Hone] Starting Suite C C11 SRAM-Resident CPU Benchmark (source={quant_checkpoint_source})", flush=True)
    bank_res = run_bank_benchmark(**c11_cfg, seed=args.seed)
    if quant_trained_model is not None:
        exported_res = benchmark_exported_model_weights(quant_trained_model, passes=25, seed=args.seed)
        exported_res["checkpoint_source"] = quant_checkpoint_source
        exported_res.update(post_hoc_tern_meta)
    else:
        exported_res = {"skipped": True, "checkpoint_source": quant_checkpoint_source}
    report["suite_c_c11_cpu"] = {
        "bank_benchmark": bank_res,
        "trained_weights_benchmark": exported_res,
    }
    report["total_wall_time_s"] = round(time.perf_counter() - t_global, 2)
    report["peak_rss_mib"] = round(_peak_rss_mib(), 2)

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Hone] COMPLETE in {report['total_wall_time_s']}s -> {out_path}", flush=True)
    print("=== HONE_RESULT_JSON_BEGIN ===")
    print(json.dumps(report))
    print("=== HONE_RESULT_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
