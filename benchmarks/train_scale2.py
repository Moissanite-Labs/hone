"""Scale-2 (~131M params) Braided Hone-0 Training, Evaluation, H7+H14b Micro-Plasticity & SRAM Export.

Executes Phase 2 controlled experiments on NVIDIA H200 (or Scale-0 CPU smoke test):
  --mode lm:
    1. Hone-0-Scale2-Braided-Ternary    (~130.7M, full braided H1+H2/H6+H3/H4+H5+H8+H11+H12+H13, 1.67 bpw)
    2. Baseline-Transformer-Scale2-BF16 (~133.1M, matched iso-param <2% & iso-FLOP <2% dense Transformer)
    3. Null-H6-Scale2-EuclideanTernary  (~130.7M, matched Euclidean-ternary ablation null)
    Trained on real open text (WikiText-103 + FineWeb-Edu sample-10BT, train-only BPE-8192) with
    disjoint held-out validation on BOTH domains, followed by:
      - Compact 1.67 bpw SRAM binary export (`hone_scale2_167bpw.hsram` + `manifest.json` + `parity_ref.npz`)
      - H7+H14b LM Wishart-Orthogonal Micro-Plasticity (WikiText-103 anchor vs disjoint STEM FineWeb-Edu Skill-B)
        exporting content-hashed <=512 KiB `hone_scale2_skillb.wpatch` for Phase 3 local CPU SRAM hot-swap.

  --mode algo:
    1. Hone-0-Scale2-Braided-Ternary    (~122.5M at vocab=256)
    2. Baseline-Transformer-Scale2-BF16 (~124.9M at vocab=256)
    3. Null-H6-Scale2-EuclideanTernary  (~122.5M at vocab=256)
    Trained on LongRangeMultiHopGenerator (L=256: B1 mod easy/hard, B2_assoc_L256, B2_3hop_long, B3_fact_kb),
    followed by:
      - H7+H14b Algo Wishart-Orthogonal Micro-Plasticity (wishart_orth vs random_lora vs a0_collapse)
        verifying >=3x forgetting reduction, >=5x spectral leakage reduction, Skill-B lift, <=512 KiB patch,
        and 1-byte tamper rejection.
      - H8 Woodbury fast-weight context exact L=16..512 scaling verification (O(d_k^2) constant state).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn

from benchmarks.datasets import (
    LongRangeMultiHopGenerator,
    MixedTokenStreamDataset,
    TokenStreamDataset,
    load_scale2_open_text_mixture,
    make_synthetic_lm_streams,
)
from hone.config import HoneConfig, make_scale0_cpu_config, make_scale2_gpu_config
from hone.export_sram import export_hone_sram_package, load_hone_sram_into_model
from hone.memory import QuadraticKVAttentionControl, WoodburyContextCompiler
from hone.model import BaselineTransformer, HoneModel, compute_model_profile
from hone.objective import compute_hone_loss
from hone.plasticity import (
    attach_wishart_adapters,
    collect_anchor_grams,
    export_wishart_skill_patch,
    verify_wishart_skill_patch,
)


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def _select_wishart_target_layers(model: nn.Module) -> List[str]:
    """Select residual-writing attention.wo and ffn.w_down projections across all core blocks.

    At Scale-2 (6 core blocks x 2 layers = 12 layers, rank=8), produces a compact <=512 KiB
    INT8+zlib proof-carrying skill patch while spanning the full depth of the refinement core.
    """
    targets: List[str] = []
    for name, mod in model.named_modules():
        if name.startswith("core.blocks.") and (name.endswith(".attn.wo") or name.endswith(".ffn.w_down")):
            if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
                targets.append(name)
    return targets


def _build_scale2_arms(base_cfg: HoneConfig) -> List[Tuple[str, str, HoneConfig]]:
    """Construct the 3 matched Scale-2 arms: Braided Hone-0, Dense Baseline, Euclidean-Ternary Null."""
    hone_cfg = base_cfg.clone()
    base_tf_cfg = base_cfg.clone(
        surprise_weight_alpha=0.0,
        ponder_loss_weight=0.0,
        contraction_loss_weight=0.0,
    )
    null_h6_cfg = base_cfg.clone(
        quant_mode="ternary",
        gauge_mode="euclidean",
        use_sphere_norm=False,
        use_key_bias_gauge=False,
        use_wishart_quant=False,
        quantize_memory_values=True,
    )
    return [
        ("Hone-0-Scale2-Braided-Ternary", "hone", hone_cfg),
        ("Baseline-Transformer-Scale2-BF16", "baseline", base_tf_cfg),
        ("Null-H6-Scale2-EuclideanTernary", "hone", null_h6_cfg),
    ]


@torch.no_grad()
def eval_lm_stream(
    model: nn.Module,
    val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    cfg: HoneConfig,
    use_amp: bool,
    early_exit_eval: bool = False,
) -> Dict[str, Any]:
    was_training = model.training
    model.eval()
    total_ce = 0.0
    total_expected_steps = 0.0
    total_executed_steps = 0.0
    total_active = 0.0
    total_prox_before = 0.0
    total_prox_after = 0.0
    n_prox = 0
    route_acc = {"core": 0.0, "mem": 0.0, "wb": 0.0}
    n_route = 0
    n_b = 0

    for x, y in val_batches:
        with torch.amp.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(x, early_exit_eval=early_exit_eval)
            _, metrics = compute_hone_loss(logits, y, aux, cfg)
        total_ce += float(metrics["raw_ce"].item())
        exp_k = float(metrics["mean_steps"].item())
        total_expected_steps += exp_k
        if "executed_steps" in aux:
            exec_k = float(aux["executed_steps"].item())
        elif isinstance(model, HoneModel):
            exec_k = float(cfg.k_max if cfg.adaptive_depth else cfg.k_fixed)
        else:
            exec_k = exp_k
        total_executed_steps += exec_k
        if "delta_active_mean" in aux:
            total_active += float(aux["delta_active_mean"].item())
        if "prox_violation_after" in aux:
            total_prox_before += float(aux["prox_violation_before"].item())
            total_prox_after += float(aux["prox_violation_after"].item())
            n_prox += 1
        if "route_core_w" in aux:
            route_acc["core"] += float(aux["route_core_w"].item())
            route_acc["mem"] += float(aux["route_mem_w"].item())
            route_acc["wb"] += float(aux["route_wb_w"].item())
            n_route += 1
        n_b += 1

    model.train(was_training)
    mean_ce = total_ce / float(max(1, n_b))
    mean_exp_steps = round(total_expected_steps / float(max(1, n_b)), 4)
    mean_exec_steps = round(total_executed_steps / float(max(1, n_b)), 4)
    out: Dict[str, Any] = {
        "val_ce": round(mean_ce, 5),
        "val_ppl": round(math.exp(min(mean_ce, 20.0)), 4),
        "val_expected_steps": mean_exp_steps,
        "val_executed_steps": mean_exec_steps,
        "val_mean_steps": mean_exp_steps,
    }
    if total_active > 0.0:
        out["delta_active_mean"] = round(total_active / float(max(1, n_b)), 4)
    if n_prox > 0:
        out["prox_violation_before"] = round(total_prox_before / float(n_prox), 6)
        out["prox_violation_after"] = round(total_prox_after / float(n_prox), 8)
    if n_route > 0:
        out["route_weights"] = {k: round(v / float(n_route), 4) for k, v in route_acc.items()}
    return out


def train_lm_arm(
    arm_name: str,
    kind: str,
    cfg: HoneConfig,
    train_ds: Any,
    val_wt_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    val_fw_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    micro_batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    max_arm_seconds: float,
) -> Tuple[nn.Module, Dict[str, Any]]:
    _seed_all(cfg.seed)
    model: nn.Module = BaselineTransformer(cfg) if kind == "baseline" else HoneModel(cfg)
    model = model.to(device)
    prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=cfg.k_target)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(cfg.seed + 101)
    warmup = max(20, min(200, steps // 15))
    eff_bs = micro_batch_size * grad_accum
    toks_per_step = eff_bs * cfg.max_seq_len

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    t0 = time.perf_counter()
    ce_hist: List[float] = []
    steps_done = 0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup, lr, lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(grad_accum):
            x, y = train_ds.sample_batch(micro_batch_size, rng, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits, aux = model(x)
                loss, metrics = compute_hone_loss(logits, y, aux, cfg)
                loss_scaled = loss / float(grad_accum)
            loss_scaled.backward()
            step_ce += float(metrics["raw_ce"].item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ce_hist.append(step_ce)
        steps_done = step + 1

        if (steps_done % 200 == 0) or (steps_done == 50) or (steps_done == steps):
            el = time.perf_counter() - t0
            tps = (steps_done * toks_per_step) / max(el, 1e-6)
            eta = (steps - steps_done) * (el / max(1, steps_done))
            tail = float(np.mean(ce_hist[-20:]))
            print(
                f"[SCALE2-LM] {arm_name:34s} step={steps_done:4d}/{steps} "
                f"train_ce={tail:.4f} tok/s={tps:8.0f} elapsed={el:6.1f}s eta={eta:6.1f}s",
                flush=True,
            )
            if el >= max_arm_seconds and steps_done < steps:
                print(f"[SCALE2-LM] {arm_name} reached max_arm_seconds={max_arm_seconds}s at step {steps_done}", flush=True)
                break

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

    ev_wt = eval_lm_stream(model, val_wt_batches, cfg, use_amp=use_amp, early_exit_eval=False)
    ev_fw = eval_lm_stream(model, val_fw_batches, cfg, use_amp=use_amp, early_exit_eval=False)
    ev_wt_ee = eval_lm_stream(model, val_wt_batches, cfg, use_amp=use_amp, early_exit_eval=True) if kind == "hone" else ev_wt
    ev_fw_ee = eval_lm_stream(model, val_fw_batches, cfg, use_amp=use_amp, early_exit_eval=True) if kind == "hone" else ev_fw

    expected_k = float(0.5 * (ev_wt["val_expected_steps"] + ev_fw["val_expected_steps"]))
    executed_k = float(0.5 * (ev_wt["val_executed_steps"] + ev_fw["val_executed_steps"]))
    ee_executed_k = float(0.5 * (ev_wt_ee["val_executed_steps"] + ev_fw_ee["val_executed_steps"]))
    exec_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=executed_k)
    exp_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=expected_k)
    ee_exec_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=ee_executed_k)
    total_tokens = steps_done * toks_per_step

    summary: Dict[str, Any] = {
        "arm": arm_name,
        "kind": kind,
        "total_params": prof["total_params"],
        "non_emb_params": prof["non_emb_params"],
        "target_non_emb_flops_per_tok": prof["non_emb_flops_per_tok"],
        "executed_non_emb_flops_per_tok": exec_prof["non_emb_flops_per_tok"],
        "expected_depth_non_emb_flops_per_tok": exp_prof["non_emb_flops_per_tok"],
        "early_exit_executed_non_emb_flops_per_tok": ee_exec_prof["non_emb_flops_per_tok"],
        "val_expected_steps": round(expected_k, 4),
        "val_executed_steps": round(executed_k, 4),
        "steps_completed": steps_done,
        "train_tokens": total_tokens,
        "train_time_s": round(elapsed, 2),
        "train_tok_per_s": round(total_tokens / max(elapsed, 1e-6), 1),
        "peak_cuda_mib": round(peak_vram, 1),
        "train_ce_tail20": round(float(np.mean(ce_hist[-20:])), 5),
        "val_wt103": ev_wt,
        "val_fwedu": ev_fw,
        "val_wt103_early_exit": ev_wt_ee,
        "val_fwedu_early_exit": ev_fw_ee,
    }
    print(
        f"[SCALE2-LM-DONE] {arm_name:34s} WT103_PPL={ev_wt['val_ppl']:7.3f} "
        f"FWEDU_PPL={ev_fw['val_ppl']:7.3f} K_exec={executed_k:.2f} K_exp={expected_k:.2f} "
        f"VRAM={peak_vram:7.1f}MiB time={elapsed:6.1f}s",
        flush=True,
    )
    return model, summary


def run_h7_lm_micro_plasticity(
    anchor_model: nn.Module,
    anchor_cal_ds: TokenStreamDataset,
    anchor_val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    skillb_train_ds: TokenStreamDataset,
    skillb_val_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    cfg: HoneConfig,
    adapt_steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    stage_dir: Optional[Path] = None,
    a_rel: Optional[float] = None,
    use_cosine_lr: bool = False,
    patch_filename: str = "hone_scale2_skillb.wpatch",
) -> Dict[str, Any]:
    """H7+H14b Wishart-Orthogonal micro-plasticity on trained Scale-2 Hone-0 LM checkpoint.

    Calibrates anchor Gram matrices H_A strictly on anchor_cal_ds (train split; ZERO val leakage)
    and evaluates against unconstrained LoRA (`random_lora`), norm-matched untrained `random_lora_null`,
    and unregularized `a0_collapse` controls.
    """
    a_rel_val = float(cfg.wishart_a_rel if a_rel is None else a_rel)
    pre_anchor = eval_lm_stream(anchor_model, anchor_val_batches, cfg, use_amp=use_amp)
    pre_skillb = eval_lm_stream(anchor_model, skillb_val_batches, cfg, use_amp=use_amp)

    target_names = _select_wishart_target_layers(anchor_model)
    rng_cal = np.random.default_rng(cfg.seed + 1701)
    cal_inputs = [anchor_cal_ds.sample_batch(batch_size, rng_cal, device=device)[0] for _ in range(20)]
    grams = collect_anchor_grams(anchor_model, target_names, cal_inputs)

    out: Dict[str, Any] = {
        "domain": "lm_wt103_anchor_vs_stem_fwedu_skillb",
        "a_rel": a_rel_val,
        "adapt_steps": int(adapt_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "use_cosine_lr": bool(use_cosine_lr),
        "pre_anchor_val_ppl": pre_anchor["val_ppl"],
        "pre_anchor_val_ce": pre_anchor["val_ce"],
        "pre_skillb_val_ppl": pre_skillb["val_ppl"],
        "pre_skillb_val_ce": pre_skillb["val_ce"],
        "n_adapted_layers": len(target_names),
        "adapted_layers": target_names,
        "arms": {},
    }
    wishart_b_norms: Dict[str, float] = {}

    for mode in ("wishart_orth", "random_lora", "a0_collapse", "random_lora_null"):
        m_copy = copy.deepcopy(anchor_model).to(device)
        attach_mode = "random_lora" if mode == "random_lora_null" else mode
        adapters, proj_stats = attach_wishart_adapters(
            m_copy,
            grams,
            mode=attach_mode,  # type: ignore[arg-type]
            rank=cfg.plasticity_rank,
            alpha=float(cfg.plasticity_rank * 2),
            a_rel=a_rel_val,
        )
        if mode == "random_lora_null":
            # Norm-matched untrained random-direction LoRA null control
            rng_null = torch.Generator(device=device).manual_seed(cfg.seed + 9091)
            with torch.no_grad():
                for tname, ad in zip(target_names, adapters):
                    target_n = wishart_b_norms.get(tname, 1e-2)
                    rnd = torch.randn(ad.lora_B.shape, generator=rng_null, device=device, dtype=ad.lora_B.dtype)
                    rnd_n = float(torch.linalg.matrix_norm(rnd.float(), ord="fro").item())
                    if rnd_n > 1e-12:
                        ad.lora_B.copy_(rnd * (target_n / rnd_n))
        else:
            trainable = [p for p in m_copy.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            rng_tr = np.random.default_rng(cfg.seed + 7000)

            m_copy.train()
            warmup_st = max(1, adapt_steps // 10)
            for st_idx in range(adapt_steps):
                if use_cosine_lr:
                    cur_lr = _cosine_lr(st_idx, adapt_steps, warmup_st, lr, lr * 0.1)
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                x, y = skillb_train_ds.sample_batch(batch_size, rng_tr, device=device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits, aux = m_copy(x)
                    loss, _ = compute_hone_loss(
                        logits, y, aux, cfg.clone(ponder_loss_weight=0.0, contraction_loss_weight=0.0)
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            if mode == "wishart_orth":
                for tname, ad in zip(target_names, adapters):
                    wishart_b_norms[tname] = float(torch.linalg.matrix_norm(ad.lora_B.detach().float(), ord="fro").item())

        post_anchor = eval_lm_stream(m_copy, anchor_val_batches, cfg, use_amp=use_amp)
        post_skillb = eval_lm_stream(m_copy, skillb_val_batches, cfg, use_amp=use_amp)

        patch_bytes, receipt = export_wishart_skill_patch(
            m_copy,
            grams,
            skill_name=f"scale2_lm_stem_{mode}",
            a_rel=a_rel_val,
            max_anchor_leakage_bound=0.15,
            metrics={
                "anchor_pre_acc": pre_anchor["val_ppl"],
                "anchor_post_acc": post_anchor["val_ppl"],
                "skill_pre_acc": pre_skillb["val_ppl"],
                "skill_post_acc": post_skillb["val_ppl"],
            },
        )
        ok_ver, ver_info = verify_wishart_skill_patch(patch_bytes, grams, max_anchor_leakage=0.15)
        tampered = bytearray(patch_bytes)
        tampered[-1] ^= 0xFF
        tamper_ok, _ = verify_wishart_skill_patch(bytes(tampered), grams, max_anchor_leakage=0.15)

        # Valid recompressed JSON with modified payload (exercises SHA-256 check directly)
        env_tamper = json.loads(zlib.decompress(patch_bytes).decode("utf-8"))
        first_lk = next(iter(env_tamper["layers"].keys()))
        env_tamper["layers"][first_lk]["scaling"] = float(env_tamper["layers"][first_lk]["scaling"]) + 0.125
        recomp_tamper = zlib.compress(json.dumps(env_tamper, sort_keys=True, separators=(",", ":")).encode("utf-8"), level=6)
        payload_tamper_ok, _ = verify_wishart_skill_patch(recomp_tamper, grams, max_anchor_leakage=0.15)

        saved_patch_name = ""
        if mode == "wishart_orth" and stage_dir is not None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            p_path = stage_dir / patch_filename
            p_path.write_bytes(patch_bytes)
            saved_patch_name = p_path.name

        out["arms"][mode] = {
            "post_anchor_val_ppl": post_anchor["val_ppl"],
            "post_anchor_val_ce": post_anchor["val_ce"],
            "anchor_ppl_drift": round(post_anchor["val_ppl"] - pre_anchor["val_ppl"], 4),
            "anchor_ce_drift": round(post_anchor["val_ce"] - pre_anchor["val_ce"], 5),
            "post_skillb_val_ppl": post_skillb["val_ppl"],
            "skillb_ppl_reduction": round(pre_skillb["val_ppl"] - post_skillb["val_ppl"], 4),
            "skillb_ce_reduction": round(pre_skillb["val_ce"] - post_skillb["val_ce"], 5),
            "mean_effective_plastic_rank": round(float(np.mean([s["effective_plastic_rank"] for s in proj_stats.values()])), 2),
            "h14_patch_bytes": len(patch_bytes),
            "h14_patch_kib": round(len(patch_bytes) / 1024.0, 2),
            "h14_patch_verified": ok_ver,
            "h14_patch_max_leakage": ver_info.get("max_verified_leakage", -1.0),
            "h14_patch_mean_leakage": ver_info.get("mean_verified_leakage", -1.0),
            "h14_tamper_rejected": (not tamper_ok) and (not payload_tamper_ok),
            "h14_tamper_corrupt_zlib_rejected": not tamper_ok,
            "h14_tamper_payload_sha256_rejected": not payload_tamper_ok,
            "h14_patch_sha256": receipt.payload_sha256,
            "saved_patch_file": saved_patch_name,
        }
        print(
            f"[H7-LM] mode={mode:14s} anchor_drift={out['arms'][mode]['anchor_ppl_drift']:+.3f}PPL "
            f"skillb_gain={out['arms'][mode]['skillb_ppl_reduction']:+.3f}PPL "
            f"leak={out['arms'][mode]['h14_patch_mean_leakage']:.4f} "
            f"size={out['arms'][mode]['h14_patch_kib']:.1f}KiB ver={ok_ver}",
            flush=True,
        )
        del m_copy, adapters
        if device.type == "cuda":
            torch.cuda.empty_cache()

    w_arm = out["arms"]["wishart_orth"]
    r_arm = out["arms"]["random_lora"]
    out["comparisons"] = {
        "leakage_reduction_ratio_vs_lora": round(
            float(r_arm["h14_patch_mean_leakage"]) / max(float(w_arm["h14_patch_mean_leakage"]), 1e-6), 2
        ),
        "anchor_ce_drift_reduction_vs_lora": round(
            max(0.0, float(r_arm["anchor_ce_drift"])) / max(abs(float(w_arm["anchor_ce_drift"])), 1e-6), 2
        ),
        "patch_within_512kib": bool(w_arm["h14_patch_kib"] <= 512.0),
    }
    return out


# --------------------------------------------------------------------------- #
# Scale-2 Long-Range Multi-Hop & Associative Recall Suite (L = 256)           #
# --------------------------------------------------------------------------- #

_ALGO_TASK_NAMES = {
    1: "B1_mod_easy_1hop",
    2: "B1_mod_hard_4_5hop",
    3: "B2_assoc_L256",
    4: "B2_3hop_long_L256",
    5: "B3_fact_kb_512",
    6: "SkillB_disjoint",
}


@torch.no_grad()
def eval_long_range_algo(
    model: nn.Module,
    gen: LongRangeMultiHopGenerator,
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

    correct_by_task: Dict[int, int] = {}
    total_by_task: Dict[int, int] = {}
    steps_by_task: Dict[int, List[float]] = {}
    total_ce = 0.0
    total_executed_steps = 0.0
    total_expected_steps = 0.0

    for _ in range(n_batches):
        batch = gen.sample_skillb_batch(batch_size, rng, device) if skill_b else gen.sample_anchor_batch(batch_size, rng, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(batch.input_ids, early_exit_eval=False)
            _, metrics = compute_hone_loss(logits, batch.targets, aux, cfg)
        total_ce += float(metrics["raw_ce"].item())
        exp_k_batch = float(metrics["mean_steps"].item())
        total_expected_steps += exp_k_batch
        if "executed_steps" in aux:
            exec_k_batch = float(aux["executed_steps"].item())
        elif isinstance(model, HoneModel):
            exec_k_batch = float(cfg.k_max if cfg.adaptive_depth else cfg.k_fixed)
        else:
            exec_k_batch = exp_k_batch
        total_executed_steps += exec_k_batch

        row_idx = torch.arange(batch.input_ids.shape[0], device=device)
        ans_logits = logits[row_idx, batch.answer_pos, :]
        preds = ans_logits.argmax(dim=-1)
        golds = batch.targets[row_idx, batch.answer_pos]
        exp_steps = aux["expected_steps"][row_idx, batch.answer_pos].detach().cpu().numpy()
        tids = batch.task_ids.detach().cpu().numpy()
        ok = (preds == golds).detach().cpu().numpy()

        for i in range(len(tids)):
            tid = int(tids[i])
            correct_by_task[tid] = correct_by_task.get(tid, 0) + int(ok[i])
            total_by_task[tid] = total_by_task.get(tid, 0) + 1
            steps_by_task.setdefault(tid, []).append(float(exp_steps[i]))

    model.train(was_training)
    per_task: Dict[str, Dict[str, float]] = {}
    tot_c = 0
    tot_n = 0
    for tid in sorted(total_by_task.keys()):
        c = correct_by_task[tid]
        n = total_by_task[tid]
        tot_c += c
        tot_n += n
        task_exp = round(float(np.mean(steps_by_task[tid])), 4)
        per_task[_ALGO_TASK_NAMES.get(tid, f"task_{tid}")] = {
            "acc": round(float(c) / float(max(1, n)), 4),
            "expected_steps": task_exp,
            "mean_steps": task_exp,
            "n": n,
        }
    return {
        "overall_acc": round(float(tot_c) / float(max(1, tot_n)), 4),
        "val_ce": round(total_ce / float(max(1, n_batches)), 5),
        "val_expected_steps": round(total_expected_steps / float(max(1, n_batches)), 4),
        "val_executed_steps": round(total_executed_steps / float(max(1, n_batches)), 4),
        "per_task": per_task,
    }


def train_algo_arm(
    arm_name: str,
    kind: str,
    cfg: HoneConfig,
    gen: LongRangeMultiHopGenerator,
    steps: int,
    batch_size: int,
    lr: float,
    eval_batches: int,
    device: torch.device,
    use_amp: bool,
    max_arm_seconds: float,
) -> Tuple[nn.Module, Dict[str, Any]]:
    _seed_all(cfg.seed)
    model: nn.Module = BaselineTransformer(cfg) if kind == "baseline" else HoneModel(cfg)
    model = model.to(device)
    prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=cfg.k_target)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = np.random.default_rng(cfg.seed + 303)
    warmup = max(20, min(120, steps // 12))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    t0 = time.perf_counter()
    ce_hist: List[float] = []
    steps_done = 0

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, warmup, lr, lr * 0.1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        batch = gen.sample_anchor_batch(batch_size, rng, device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits, aux = model(batch.input_ids)
            loss, metrics = compute_hone_loss(logits, batch.targets, aux, cfg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        ce_hist.append(float(metrics["raw_ce"].item()))
        steps_done = step + 1

        if (steps_done % 200 == 0) or (steps_done == steps):
            el = time.perf_counter() - t0
            tail = float(np.mean(ce_hist[-20:]))
            print(
                f"[SCALE2-ALGO] {arm_name:34s} step={steps_done:4d}/{steps} "
                f"train_ce={tail:.4f} elapsed={el:6.1f}s",
                flush=True,
            )
            if el >= max_arm_seconds and steps_done < steps:
                break

    elapsed = time.perf_counter() - t0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    ev = eval_long_range_algo(model, gen, cfg, n_batches=eval_batches, batch_size=batch_size, device=device, use_amp=use_amp)

    all_steps = [v["expected_steps"] for v in ev["per_task"].values()]
    expected_k = float(np.mean(all_steps)) if all_steps else float(ev["val_expected_steps"])
    executed_k = float(ev["val_executed_steps"])
    exec_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=executed_k)
    exp_prof = compute_model_profile(model, seq_len=cfg.max_seq_len, mean_k=expected_k)

    k_easy = ev["per_task"].get("B1_mod_easy_1hop", {}).get("expected_steps", expected_k)
    k_hard = ev["per_task"].get("B1_mod_hard_4_5hop", {}).get("expected_steps", expected_k)
    fact_acc = ev["per_task"].get("B3_fact_kb_512", {}).get("acc", 0.0)
    facts_per_executed_gflop = (fact_acc * 512.0) / max(exec_prof["non_emb_flops_per_tok"] / 1e9, 1e-6)
    facts_per_expected_depth_gflop = (fact_acc * 512.0) / max(exp_prof["non_emb_flops_per_tok"] / 1e9, 1e-6)

    summary: Dict[str, Any] = {
        "arm": arm_name,
        "kind": kind,
        "total_params": prof["total_params"],
        "target_non_emb_flops_per_tok": prof["non_emb_flops_per_tok"],
        "executed_non_emb_flops_per_tok": exec_prof["non_emb_flops_per_tok"],
        "expected_depth_non_emb_flops_per_tok": exp_prof["non_emb_flops_per_tok"],
        "val_expected_steps": round(expected_k, 4),
        "val_executed_steps": round(executed_k, 4),
        "steps_completed": steps_done,
        "train_time_s": round(elapsed, 2),
        "peak_cuda_mib": round(peak_vram, 1),
        "overall_acc": ev["overall_acc"],
        "val_ce": ev["val_ce"],
        "per_task": ev["per_task"],
        "facts_per_executed_gflop": round(facts_per_executed_gflop, 1),
        "facts_per_expected_depth_gflop": round(facts_per_expected_depth_gflop, 1),
        "adaptive_step_delta_hard_minus_easy": round(k_hard - k_easy, 4),
    }
    print(
        f"[SCALE2-ALGO-DONE] {arm_name:34s} overall={ev['overall_acc']:.4f} "
        f"assocL256={ev['per_task'].get('B2_assoc_L256', {}).get('acc', 0.0):.4f} "
        f"3hopL256={ev['per_task'].get('B2_3hop_long_L256', {}).get('acc', 0.0):.4f} "
        f"fact={fact_acc:.4f} time={elapsed:.1f}s",
        flush=True,
    )
    return model, summary


def run_h7_algo_micro_plasticity(
    anchor_model: nn.Module,
    gen: LongRangeMultiHopGenerator,
    cfg: HoneConfig,
    adapt_steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    use_amp: bool,
    stage_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """H7+H14b Wishart-Orthogonal micro-plasticity on trained Scale-2 Hone-0 multi-hop model."""
    pre_anchor = eval_long_range_algo(anchor_model, gen, cfg, n_batches=16, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=False, seed=7777)
    pre_skillb = eval_long_range_algo(anchor_model, gen, cfg, n_batches=16, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=True, seed=8888)

    target_names = _select_wishart_target_layers(anchor_model)
    rng_cal = np.random.default_rng(31415)
    cal_batches = [gen.sample_anchor_batch(batch_size, rng_cal, device).input_ids for _ in range(24)]
    grams = collect_anchor_grams(anchor_model, target_names, cal_batches)

    out: Dict[str, Any] = {
        "domain": "algo_long_range_L256_anchor_vs_skillb",
        "pre_anchor_acc": pre_anchor["overall_acc"],
        "pre_anchor_ce": pre_anchor["val_ce"],
        "pre_skillb_acc": pre_skillb["overall_acc"],
        "n_adapted_layers": len(target_names),
        "adapted_layers": target_names,
        "arms": {},
    }

    wishart_b_norms: Dict[str, float] = {}

    for mode in ("wishart_orth", "random_lora", "a0_collapse", "random_lora_null"):
        m_copy = copy.deepcopy(anchor_model).to(device)
        attach_mode = "random_lora" if mode == "random_lora_null" else mode
        adapters, proj_stats = attach_wishart_adapters(
            m_copy,
            grams,
            mode=attach_mode,  # type: ignore[arg-type]
            rank=cfg.plasticity_rank,
            alpha=float(cfg.plasticity_rank * 2),
            a_rel=cfg.wishart_a_rel,
        )
        if mode == "random_lora_null":
            rng_null = torch.Generator(device=device).manual_seed(cfg.seed + 9092)
            with torch.no_grad():
                for tname, ad in zip(target_names, adapters):
                    target_n = wishart_b_norms.get(tname, 1e-2)
                    rnd = torch.randn(ad.lora_B.shape, generator=rng_null, device=device, dtype=ad.lora_B.dtype)
                    rnd_n = float(torch.linalg.matrix_norm(rnd.float(), ord="fro").item())
                    if rnd_n > 1e-12:
                        ad.lora_B.copy_(rnd * (target_n / rnd_n))
        else:
            trainable = [p for p in m_copy.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            rng_tr = np.random.default_rng(cfg.seed + 5000)

            m_copy.train()
            for _ in range(adapt_steps):
                batch = gen.sample_skillb_batch(batch_size, rng_tr, device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    logits, aux = m_copy(batch.input_ids)
                    loss, _ = compute_hone_loss(
                        logits, batch.targets, aux, cfg.clone(ponder_loss_weight=0.0, contraction_loss_weight=0.0)
                    )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
            if mode == "wishart_orth":
                for tname, ad in zip(target_names, adapters):
                    wishart_b_norms[tname] = float(torch.linalg.matrix_norm(ad.lora_B.detach().float(), ord="fro").item())

        post_anchor = eval_long_range_algo(m_copy, gen, cfg, n_batches=16, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=False, seed=7777)
        post_skillb = eval_long_range_algo(m_copy, gen, cfg, n_batches=16, batch_size=batch_size, device=device, use_amp=use_amp, skill_b=True, seed=8888)

        patch_bytes, receipt = export_wishart_skill_patch(
            m_copy,
            grams,
            skill_name=f"scale2_algo_skillb_{mode}",
            a_rel=cfg.wishart_a_rel,
            max_anchor_leakage_bound=0.15,
            metrics={
                "anchor_pre_acc": pre_anchor["overall_acc"],
                "anchor_post_acc": post_anchor["overall_acc"],
                "skill_pre_acc": pre_skillb["overall_acc"],
                "skill_post_acc": post_skillb["overall_acc"],
            },
        )
        ok_ver, ver_info = verify_wishart_skill_patch(patch_bytes, grams, max_anchor_leakage=0.15)
        tampered = bytearray(patch_bytes)
        tampered[-1] ^= 0xFF
        tamper_ok, _ = verify_wishart_skill_patch(bytes(tampered), grams, max_anchor_leakage=0.15)

        if mode == "wishart_orth" and stage_dir is not None:
            stage_dir.mkdir(parents=True, exist_ok=True)
            (stage_dir / "hone_scale2_algo_skillb.wpatch").write_bytes(patch_bytes)

        anchor_drop = round(pre_anchor["overall_acc"] - post_anchor["overall_acc"], 4)
        out["arms"][mode] = {
            "post_anchor_acc": post_anchor["overall_acc"],
            "post_anchor_ce": post_anchor["val_ce"],
            "anchor_forgetting_acc_drop": anchor_drop,
            "anchor_ce_drift": round(post_anchor["val_ce"] - pre_anchor["val_ce"], 5),
            "post_skillb_acc": post_skillb["overall_acc"],
            "skillb_acc_gain": round(post_skillb["overall_acc"] - pre_skillb["overall_acc"], 4),
            "mean_effective_plastic_rank": round(float(np.mean([s["effective_plastic_rank"] for s in proj_stats.values()])), 2),
            "h14_patch_bytes": len(patch_bytes),
            "h14_patch_kib": round(len(patch_bytes) / 1024.0, 2),
            "h14_patch_verified": ok_ver,
            "h14_patch_max_leakage": ver_info.get("max_verified_leakage", -1.0),
            "h14_patch_mean_leakage": ver_info.get("mean_verified_leakage", -1.0),
            "h14_tamper_rejected": not tamper_ok,
            "h14_patch_sha256": receipt.payload_sha256,
        }
        print(
            f"[H7-ALGO] mode={mode:14s} anchor={post_anchor['overall_acc']:.4f} (drop={anchor_drop:+.4f}) "
            f"skillb={post_skillb['overall_acc']:.4f} leak={out['arms'][mode]['h14_patch_mean_leakage']:.4f} "
            f"size={out['arms'][mode]['h14_patch_kib']:.1f}KiB ver={ok_ver}",
            flush=True,
        )
        del m_copy, adapters
        if device.type == "cuda":
            torch.cuda.empty_cache()

    w_arm = out["arms"]["wishart_orth"]
    r_arm = out["arms"]["random_lora"]
    w_drop = max(abs(float(w_arm["anchor_forgetting_acc_drop"])), 1e-4)
    r_drop = max(float(r_arm["anchor_forgetting_acc_drop"]), 0.0)
    out["comparisons"] = {
        "forgetting_reduction_ratio_vs_lora": round(r_drop / w_drop, 2),
        "leakage_reduction_ratio_vs_lora": round(
            float(r_arm["h14_patch_mean_leakage"]) / max(float(w_arm["h14_patch_mean_leakage"]), 1e-6), 2
        ),
        "patch_within_512kib": bool(w_arm["h14_patch_kib"] <= 512.0),
    }
    return out


def run_h8_woodbury_scaling_probe(d_k: int = 128) -> Dict[str, Any]:
    """Exact H8 Woodbury O(d_k^2) constant-state verification across L=16..512."""
    torch.manual_seed(2026)
    wb = WoodburyContextCompiler(key_dim=d_k, val_dim=d_k, ridge=0.1)
    rows: List[Dict[str, Any]] = []
    for L in (16, 64, 128, 256, 512):
        keys = torch.nn.functional.normalize(torch.randn(1, L, d_k, dtype=torch.float64), p=2, dim=-1)
        vals = torch.randn(1, L, d_k, dtype=torch.float64)
        q = torch.nn.functional.normalize(torch.randn(1, 8, d_k, dtype=torch.float64), p=2, dim=-1)

        dt_inc = wb.compile_incremental_woodbury(keys, vals, chunk_size=16)
        dt_cf = wb.compile_closed_form(keys, vals)
        y_wb = wb.query(dt_inc, q)
        y_exact = wb.query(dt_cf, q)
        err = float((y_wb - y_exact).abs().max().item())

        wb_bytes = wb.compiled_state_bytes(dtype_bytes=2)
        kv_bytes = QuadraticKVAttentionControl.kv_cache_bytes(L, d_k, d_k, dtype_bytes=2)
        rows.append({
            "L": L,
            "woodbury_exact_err": float(f"{err:.3e}"),
            "woodbury_state_bytes": wb_bytes,
            "kv_cache_bytes": kv_bytes,
            "kv_vs_woodbury_mem_ratio": round(float(kv_bytes) / float(max(1, wb_bytes)), 3),
        })
    return {"d_k": d_k, "scaling": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Scale-2 (~131M) Braided Hone-0 Training & Export Harness")
    parser.add_argument("--mode", choices=("lm", "algo", "both", "h7_lm_from_hsram"), default="lm")
    parser.add_argument("--scale", choices=("scale0", "scale2"), default="scale2")
    parser.add_argument("--lm-steps", type=int, default=3600)
    parser.add_argument("--algo-steps", type=int, default=1600)
    parser.add_argument("--micro-batch-size", type=int, default=64)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--algo-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--algo-lr", type=float, default=3e-4)
    parser.add_argument("--h7-steps", type=int, default=220)
    parser.add_argument("--h7-lr", type=float, default=1.5e-3)
    parser.add_argument("--h7-batch-size", type=int, default=0)
    parser.add_argument("--h7-a-rel", type=float, default=-1.0)
    parser.add_argument("--h7-cosine-lr", action="store_true")
    parser.add_argument("--h7-patch-name", type=str, default="hone_scale2_skillb.wpatch")
    parser.add_argument("--val-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-arm-seconds", type=float, default=3200.0)
    parser.add_argument("--stage-dir", type=str, default="/mnt/hone-scale2/stage")
    parser.add_argument("--output", type=str, default="/mnt/hone-scale2/scale2_results.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_path = Path(args.output)
    stage_dir = Path(args.stage_dir)
    t_global = time.perf_counter()

    results: Dict[str, Any] = {
        "phase": f"phase2_scale2_{args.mode}",
        "scale": args.scale,
        "mode": args.mode,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "phase1_h14a_verdict": "FALSIFIED_EVEN_WITH_CONTRACTION",
        "h14a_included_in_scale2": False,
    }
    _save_json(out_path, results)

    # ---------------- MODE: OPEN-TEXT MULTI-DOMAIN LM ---------------- #
    if args.mode in ("lm", "both"):
        if args.scale == "scale0":
            base_cfg = make_scale0_cpu_config(
                quant_mode="ternary",
                memory_heads=2,
                quantize_memory_values=True,
                use_woodbury_context=True,
                use_butterfly_step_mixer=True,
                use_hierarchical_routing=True,
                delta_sparse_mode=True,
                use_proximal_projection=True,
                proximal_constraint="typed_sphere",
                proximal_groups=4,
                seed=args.seed,
            )
            tr1, va1 = make_synthetic_lm_streams(vocab_size=256, seq_len=64, seed=args.seed)
            tr2, va2 = make_synthetic_lm_streams(vocab_size=256, seq_len=64, seed=args.seed + 17)
            train_mix = MixedTokenStreamDataset([tr1, tr2], [0.5, 0.5])
            val_wt_ds, val_fw_ds = va1, va2
            sb_train_ds, sb_val_ds = tr2, va2
            ds_info = {"datasets": ["synthetic_scale0_mix"], "vocab_size": 256, "seq_len": 64}
        else:
            base_cfg = make_scale2_gpu_config(seed=args.seed)
            bundle = load_scale2_open_text_mixture(
                vocab_size=base_cfg.vocab_size,
                seq_len=base_cfg.max_seq_len,
            )
            train_mix = bundle["train_mix"]
            val_wt_ds = bundle["val_wt103"]
            val_fw_ds = bundle["val_fwedu"]
            sb_train_ds = bundle["skillb_train"]
            sb_val_ds = bundle["skillb_val"]
            ds_info = bundle["info"]

        val_wt_batches = val_wt_ds.iter_eval_batches(args.micro_batch_size, args.val_batches, device=device)
        val_fw_batches = val_fw_ds.iter_eval_batches(args.micro_batch_size, args.val_batches, device=device)
        sb_val_batches = sb_val_ds.iter_eval_batches(args.micro_batch_size, min(args.val_batches, 16), device=device)

        results["lm_dataset"] = ds_info
        results["lm_arms"] = []
        _save_json(out_path, results)

        for arm_name, kind, cfg in _build_scale2_arms(base_cfg):
            model, summary = train_lm_arm(
                arm_name=arm_name,
                kind=kind,
                cfg=cfg,
                train_ds=train_mix,
                val_wt_batches=val_wt_batches,
                val_fw_batches=val_fw_batches,
                steps=args.lm_steps,
                micro_batch_size=args.micro_batch_size,
                grad_accum=args.grad_accum,
                lr=args.lr,
                device=device,
                use_amp=use_amp,
                max_arm_seconds=args.max_arm_seconds,
            )
            results["lm_arms"].append(summary)
            _save_json(out_path, results)

            if arm_name == "Hone-0-Scale2-Braided-Ternary":
                # Export compact 1.67 bpw binary + FP32 parity packet for Phase 3 CPU SRAM benchmark
                sample_ids = val_wt_batches[0][0][:1, :4].detach().cpu()
                manifest = export_hone_sram_package(model, stage_dir, sample_ids)
                results["sram_export"] = {
                    "binary_file": manifest["binary_file"],
                    "binary_bytes": manifest["binary_bytes"],
                    "binary_mib": manifest["binary_mib"],
                    "binary_sha256": manifest["binary_sha256"],
                    "parity_sha256": manifest["parity_sha256"],
                    "accounting": manifest["accounting"],
                }
                _save_json(out_path, results)

                # Run H7+H14b Wishart-Orthogonal Micro-Plasticity on trained Scale-2 LM checkpoint
                h7_lm = run_h7_lm_micro_plasticity(
                    anchor_model=model,
                    anchor_cal_ds=train_mix.streams[0],
                    anchor_val_batches=val_wt_batches,
                    skillb_train_ds=sb_train_ds,
                    skillb_val_batches=sb_val_batches,
                    cfg=cfg,
                    adapt_steps=args.h7_steps,
                    batch_size=args.micro_batch_size,
                    lr=args.h7_lr,
                    device=device,
                    use_amp=use_amp,
                    stage_dir=stage_dir,
                )
                results["h7_lm_plasticity"] = h7_lm
                _save_json(out_path, results)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---------------- MODE: LONG-RANGE MULTI-HOP ALGORITHMIC (L=256) ---------------- #
    if args.mode in ("algo", "both"):
        seq_l = 128 if args.scale == "scale0" else 256
        gen = LongRangeMultiHopGenerator(seq_len=seq_l, kb_seed=2026)
        if args.scale == "scale0":
            algo_base_cfg = make_scale0_cpu_config(
                vocab_size=256,
                max_seq_len=seq_l,
                quant_mode="ternary",
                memory_heads=2,
                quantize_memory_values=True,
                use_woodbury_context=True,
                use_butterfly_step_mixer=True,
                use_hierarchical_routing=True,
                delta_sparse_mode=True,
                use_proximal_projection=True,
                proximal_constraint="typed_sphere",
                proximal_groups=4,
                seed=args.seed,
            )
        else:
            algo_base_cfg = make_scale2_gpu_config(vocab_size=256, max_seq_len=seq_l, seed=args.seed)

        results["algo_suite"] = {"seq_len": seq_l, "vocab_size": 256, "kb_seed": 2026}
        results["algo_arms"] = []
        _save_json(out_path, results)

        for arm_name, kind, cfg in _build_scale2_arms(algo_base_cfg):
            model, summary = train_algo_arm(
                arm_name=arm_name,
                kind=kind,
                cfg=cfg,
                gen=gen,
                steps=args.algo_steps,
                batch_size=args.algo_batch_size,
                lr=args.algo_lr,
                eval_batches=min(args.val_batches, 24),
                device=device,
                use_amp=use_amp,
                max_arm_seconds=args.max_arm_seconds,
            )
            results["algo_arms"].append(summary)
            _save_json(out_path, results)

            if arm_name == "Hone-0-Scale2-Braided-Ternary":
                h7_algo = run_h7_algo_micro_plasticity(
                    anchor_model=model,
                    gen=gen,
                    cfg=cfg,
                    adapt_steps=args.h7_steps,
                    batch_size=args.algo_batch_size,
                    lr=args.h7_lr,
                    device=device,
                    use_amp=use_amp,
                    stage_dir=stage_dir,
                )
                results["h7_algo_plasticity"] = h7_algo
                _save_json(out_path, results)

            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results["h8_woodbury_scaling"] = run_h8_woodbury_scaling_probe(d_k=128)
        _save_json(out_path, results)

    # ---------------- MODE: STANDALONE H7+H14b ON DEPLOYED 1.67-BPW .HSRAM ---------------- #
    if args.mode == "h7_lm_from_hsram":
        model, manifest = load_hone_sram_into_model(stage_dir, device=device)
        cfg = model.cfg
        # Verify exact round-trip parity against saved parity_ref.npz before adapting
        parity_file = stage_dir / manifest.get("parity_file", "parity_ref.npz")
        reload_max_err = -1.0
        if parity_file.exists():
            pref = np.load(parity_file)
            s_ids = torch.from_numpy(pref["sample_ids"]).to(device)
            with torch.no_grad():
                r_logits, _ = model(s_ids, early_exit_eval=False)
            reload_max_err = float(np.max(np.abs(r_logits[0].detach().cpu().float().numpy() - pref["ref_logits_int8emb"])))
            if reload_max_err > 1e-2:
                raise RuntimeError(f"Reloaded .hsram parity check failed: max_err={reload_max_err:.4e}")
        results["reloaded_hsram"] = {
            "binary_file": manifest["binary_file"],
            "binary_sha256": manifest["binary_sha256"],
            "reload_int8emb_max_abs_err": float(f"{reload_max_err:.3e}"),
        }

        if args.scale == "scale0":
            tr1, va1 = make_synthetic_lm_streams(vocab_size=cfg.vocab_size, seq_len=cfg.max_seq_len, seed=args.seed)
            tr2, va2 = make_synthetic_lm_streams(vocab_size=cfg.vocab_size, seq_len=cfg.max_seq_len, seed=args.seed + 17)
            anchor_cal_ds, val_wt_ds, sb_train_ds, sb_val_ds = tr1, va1, tr2, va2
            ds_info = {"datasets": ["synthetic_scale0_mix"], "vocab_size": cfg.vocab_size, "seq_len": cfg.max_seq_len}
        else:
            bundle = load_scale2_open_text_mixture(vocab_size=cfg.vocab_size, seq_len=cfg.max_seq_len)
            anchor_cal_ds = bundle["train_mix"].streams[0]
            val_wt_ds = bundle["val_wt103"]
            sb_train_ds = bundle["skillb_train"]
            sb_val_ds = bundle["skillb_val"]
            ds_info = bundle["info"]

        val_wt_batches = val_wt_ds.iter_eval_batches(args.micro_batch_size, args.val_batches, device=device)
        sb_val_batches = sb_val_ds.iter_eval_batches(args.micro_batch_size, min(args.val_batches, 16), device=device)
        results["lm_dataset"] = ds_info

        h7_bs = args.h7_batch_size if args.h7_batch_size > 0 else args.micro_batch_size
        h7_a_rel = args.h7_a_rel if args.h7_a_rel > 0.0 else None
        h7_lm = run_h7_lm_micro_plasticity(
            anchor_model=model,
            anchor_cal_ds=anchor_cal_ds,
            anchor_val_batches=val_wt_batches,
            skillb_train_ds=sb_train_ds,
            skillb_val_batches=sb_val_batches,
            cfg=cfg,
            adapt_steps=args.h7_steps,
            batch_size=h7_bs,
            lr=args.h7_lr,
            device=device,
            use_amp=use_amp,
            stage_dir=stage_dir,
            a_rel=h7_a_rel,
            use_cosine_lr=args.h7_cosine_lr,
            patch_filename=args.h7_patch_name,
        )
        results["h7_lm_plasticity"] = h7_lm
        _save_json(out_path, results)

    wall_s = time.perf_counter() - t_global
    results["total_wall_time_s"] = round(wall_s, 2)
    results["estimated_h200_usd"] = round((wall_s / 3600.0) * 5.0, 4)
    _save_json(out_path, results)
    print(f"[SCALE2-COMPLETE] mode={args.mode} wall={wall_s:.1f}s est_h200_usd=${results['estimated_h200_usd']:.4f}", flush=True)


if __name__ == "__main__":
    main()
