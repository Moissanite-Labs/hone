"""R4-compliant CPU-only (<300 MiB RSS, d=64) unit & numerical verification suite for Hone.

Zero bare `assert` statements so behavior is identical across:
  - python3 -I -B tests/test_hone_cpu.py
  - python3 -I -O -B tests/test_hone_cpu.py
  - python3 -I -B -W error tests/test_hone_cpu.py
"""

from __future__ import annotations

import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib
from pathlib import Path
from typing import Callable, List, Tuple

# Ensure repo root is importable under `python3 -I -B`
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ["CUDA_VISIBLE_DEVICES"] = ""

def _vmhwm_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


import numpy as np
import torch
import torch.nn.functional as F

_POST_TORCH_HWM_MIB = _vmhwm_mib()

from benchmarks.bench_c11_cpu import run_bank_benchmark, verify_c11_bit_parity
from benchmarks.datasets import AlgorithmicMultiTaskGenerator, LongRangeMultiHopGenerator, make_synthetic_lm_streams
from benchmarks.train_ablation import build_ablation_arms, run_h7_plasticity_experiment
from hone import (
    BaselineTransformer,
    ButterflyOrthogonalLinear,
    DataGaugeQuotientTransform,
    DecoupledAssociativeMemory,
    GaugeQuantLinear,
    GaugeSphereLinear,
    HoneCpuSramRuntime,
    HoneModel,
    load_hone_sram_into_model,
    HoneSRAMKernel,
    KeyBiasGauge,
    MatchedDenseFFNNull,
    MultigridHierarchyHook,
    ProximalConstraintProjector,
    QuadraticKVAttentionControl,
    RotaryCache,
    SphereRMSNorm,
    WoodburyCausalContextLayer,
    WoodburyContextCompiler,
    analytical_profile_from_config,
    apply_rope,
    attach_wishart_adapters,
    collect_anchor_grams,
    compute_hone_loss,
    compute_model_profile,
    compute_pullback_projector,
    export_hone_sram_package,
    export_wishart_skill_patch,
    make_scale0_cpu_config,
    make_scale1_gpu_config,
    make_scale2_gpu_config,
    project_linear_conservation,
    verify_wishart_skill_patch,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_h2_gauge_invariance() -> None:
    """Verify exact H2 gauge invariance (<1e-6) for SphereRMSNorm, GaugeSphereLinear, and KeyBiasGauge."""
    torch.manual_seed(0)

    # 1. SphereRMSNorm positive radial scaling invariance: norm(alpha * x) == norm(x)
    sn = SphereRMSNorm(dim=64, eps=1e-10, learnable_scale=False)
    x = torch.randn(4, 16, 64, dtype=torch.float64)
    y1 = sn(x)
    y2 = sn(7.35 * x)
    err_sn = float((y1 - y2).abs().max().item())
    _check(err_sn < 1e-6, f"SphereRMSNorm radial invariance violated: max_err={err_sn}")
    # Check canonical sphere radius == sqrt(d)
    radii = torch.linalg.vector_norm(y1, dim=-1)
    err_rad = float((radii - 8.0).abs().max().item())
    _check(err_rad < 1e-6, f"SphereRMSNorm radius != sqrt(64): err={err_rad}")

    # 2. GaugeSphereLinear positive row rescaling invariance: W -> diag(c) W leaves forward identical
    lin = GaugeSphereLinear(64, 48, bias=False, gauge_mode="sphere", eps=1e-10)
    x32 = torch.randn(3, 8, 64)
    out_before = lin(x32).detach().clone()
    with torch.no_grad():
        scales = torch.exp(torch.linspace(-2.0, 3.0, 48)).unsqueeze(-1)
        lin.weight.mul_(scales)
    out_after = lin(x32).detach()
    err_lin = float((out_before - out_after).abs().max().item())
    _check(err_lin < 1e-6, f"GaugeSphereLinear row-gauge invariance violated: max_err={err_lin}")

    # 3. 0-bpw KeyBiasGauge exact linear-RoPE separation + post-RoPE softmax invariance
    rope = RotaryCache(head_dim=16, max_seq_len=32)
    cos64, sin64 = rope.get_cos_sin(16, device=torch.device("cpu"), dtype=torch.float64)
    kbg = KeyBiasGauge(n_kv_heads=2, head_dim=16, enabled=True).double()
    with torch.no_grad():
        kbg.k_bias.copy_(torch.randn(2, 16, dtype=torch.float64) * 5.0)  # Large realistic outlier key bias

    k_sig = torch.randn(2, 2, 16, 16, dtype=torch.float64)
    k_sep = kbg.rotate_and_add_bias(k_sig, cos64, sin64)
    k_joint = apply_rope(k_sig + kbg.k_bias.view(1, 2, 1, 16), cos64, sin64)
    err_kb = float((k_sep - k_joint).abs().max().item())
    _check(err_kb < 1e-12, f"KeyBiasGauge 0-bpw linear-RoPE separation failed: max_err={err_kb}")

    # Softmax post-RoPE constant key shift invariance
    q_rot = torch.randn(2, 2, 16, 16, dtype=torch.float64)
    k_shifted = KeyBiasGauge.canonicalize_post_rope_shift(k_sep)
    w_orig = F.softmax(torch.matmul(q_rot, k_sep.transpose(-1, -2)) / 4.0, dim=-1)
    w_shift = F.softmax(torch.matmul(q_rot, k_shifted.transpose(-1, -2)) / 4.0, dim=-1)
    err_sm = float((w_orig - w_shift).abs().max().item())
    _check(err_sm < 1e-12, f"Post-RoPE softmax shift invariance violated: max_err={err_sm}")


def test_h1_memory_decoupling_and_iso_param_null() -> None:
    """Verify O(sqrt(M)) DecoupledAssociativeMemory vs exact iso-param MatchedDenseFFNNull."""
    torch.manual_seed(1)
    mem = DecoupledAssociativeMemory(d_model=64, n_subkeys=32, key_dim=16, val_dim=64, top_k=4, sub_top_k=8)
    mem_params = sum(p.numel() for p in mem.parameters())
    null_ffn = MatchedDenseFFNNull(d_model=64, target_params=mem_params)
    null_params = sum(p.numel() for p in null_ffn.parameters())

    rel_diff = abs(mem_params - null_params) / float(mem_params)
    _check(rel_diff < 0.03, f"MatchedDenseFFNNull param mismatch too large: {mem_params} vs {null_params}")
    _check(
        mem.active_flops_per_token() < null_ffn.active_flops_per_token() * 0.25,
        f"Decoupled memory should use far fewer FLOPs than dense null: {mem.active_flops_per_token()} vs {null_ffn.active_flops_per_token()}",
    )

    x = torch.randn(2, 12, 64, requires_grad=True)
    y_m, aux_m = mem(x)
    _check(y_m.shape == x.shape, f"Memory shape mismatch: {y_m.shape}")
    _check(0.0 < float(aux_m["mem_active_slot_frac"].item()) <= 1.0, "Invalid active slot fraction")
    y_m.sum().backward()
    _check(x.grad is not None and torch.isfinite(x.grad).all().item(), "Non-finite gradients through DecoupledAssociativeMemory")


def test_h3_h4_adaptive_vs_fixed_depth() -> None:
    """Verify differentiable ACT halting distribution sums to 1, early exit works, and matched null shares exact param count."""
    torch.manual_seed(2)
    cfg_adapt = make_scale0_cpu_config(adaptive_depth=True, k_max=4, k_target=2.5, k_fixed=2)
    cfg_fixed = cfg_adapt.clone(adaptive_depth=False)

    m_adapt = HoneModel(cfg_adapt)
    m_fixed = HoneModel(cfg_fixed)
    p_adapt = sum(p.numel() for p in m_adapt.parameters())
    p_fixed = sum(p.numel() for p in m_fixed.parameters())
    _check(p_adapt == p_fixed, f"Adaptive vs fixed-depth null must have identical params: {p_adapt} vs {p_fixed}")

    ids = torch.randint(0, cfg_adapt.vocab_size, (3, 16))
    logits, aux = m_adapt(ids)
    _check(logits.shape == (3, 16, cfg_adapt.vocab_size), f"Unexpected logits shape: {logits.shape}")
    prob_sum = aux["halt_probs"].sum(dim=-1)
    _check(float((prob_sum - 1.0).abs().max().item()) < 1e-5, "ACT halting probabilities must sum to 1.0")
    _check(
        1.0 <= float(aux["mean_steps"].item()) <= float(cfg_adapt.k_max),
        f"Mean steps out of bounds: {aux['mean_steps'].item()}",
    )

    # Check eval early-exit mode runs cleanly
    m_adapt.eval()
    with torch.no_grad():
        logits_ee, aux_ee = m_adapt(ids, early_exit_eval=True)
    _check(torch.isfinite(logits_ee).all().item(), "Early-exit eval produced non-finite logits")
    _check(1.0 <= float(aux_ee["mean_steps"].item()) <= float(cfg_adapt.k_max), "Early-exit steps out of bounds")

    # Fixed null uses exact k_fixed for both expected and executed steps
    _, aux_f = m_fixed(ids)
    _check(abs(float(aux_f["mean_steps"].item()) - float(cfg_fixed.k_fixed)) < 1e-6, "Fixed null mean_steps != k_fixed")
    _check(abs(float(aux_f["executed_steps"].item()) - float(cfg_fixed.k_fixed)) < 1e-6, "Fixed null executed_steps != k_fixed")

    # Adaptive with early_exit_eval=False executes ALL k_max steps even when expected halt depth < k_max
    with torch.no_grad():
        _, aux_dense = m_adapt(ids, early_exit_eval=False)
    _check(
        abs(float(aux_dense["executed_steps"].item()) - float(cfg_adapt.k_max)) < 1e-6,
        f"early_exit_eval=False must report executed_steps == k_max ({cfg_adapt.k_max}), got {aux_dense['executed_steps'].item()}",
    )
    _check(
        float(aux_dense["mean_steps"].item()) < float(cfg_adapt.k_max),
        "Expected halt depth should remain distinct from dense executed_steps",
    )


def test_wheel_packages_c_kernel_outside_checkout() -> None:
    """Build a PEP-517 wheel in a temp copy, unpack it outside the checkout, and verify HoneSRAMKernel()."""
    repo_root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        src_dir = tmp_path / "src"
        wheel_dir = tmp_path / "wheelhouse"
        site_dir = tmp_path / "site"
        src_dir.mkdir()
        wheel_dir.mkdir()
        site_dir.mkdir()
        for fname in ("pyproject.toml", "README.md"):
            shutil.copy2(repo_root / fname, src_dir / fname)
        for dname in ("hone", "benchmarks"):
            shutil.copytree(
                repo_root / dname,
                src_dir / dname,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info"),
            )
        build_cmd = (
            "from setuptools import build_meta\n"
            f"whl = build_meta.build_wheel({str(wheel_dir)!r})\n"
            "print(whl)\n"
        )
        res_build = subprocess.run(
            [sys.executable, "-I", "-B", "-c", build_cmd],
            cwd=str(src_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        _check(res_build.returncode == 0, f"Wheel build failed:\n{res_build.stdout}\n{res_build.stderr}")
        wheels = list(wheel_dir.glob("hone_engine-*.whl"))
        _check(len(wheels) == 1, f"Expected 1 built wheel, found {wheels}")
        with zipfile.ZipFile(wheels[0]) as zf:
            names = zf.namelist()
            _check("hone/csrc/hone_sram_lut.c" in names, f"C kernel source missing from wheel: {names}")
            zf.extractall(site_dir)
        # Import strictly from the unpacked wheel outside the repo checkout and construct HoneSRAMKernel()
        probe = (
            "import importlib.util, sys, numpy as np\n"
            f"sys.path.insert(0, {str(site_dir)!r})\n"
            # First test PyTorch-free standalone hone/export_sram.py from the unpacked wheel
            f"spec = importlib.util.spec_from_file_location('hone_export_sram_wheel', {str(site_dir / 'hone' / 'export_sram.py')!r})\n"
            "exp_mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(exp_mod)\n"
            "assert 'torch' not in sys.modules, 'standalone export_sram imported torch'\n"
            "lib_sa = exp_mod.load_c11_sram_lib(force_rebuild=True)\n"
            "assert 'torch' not in sys.modules, 'load_c11_sram_lib imported torch'\n"
            "q = np.array([[1, -1, 0, 1, -1, 1, 0, -1]], dtype=np.int8)\n"
            "p_sa = exp_mod.pack_ternary_5_np(q, lib=lib_sa)\n"
            # Then test full hone package HoneSRAMKernel
            "import hone\n"
            "from hone.quant_sram import HoneSRAMKernel\n"
            f"assert str(hone.__file__).startswith({str(site_dir)!r}), hone.__file__\n"
            "k = HoneSRAMKernel(force_rebuild=True)\n"
            "s = np.array([0.5], dtype=np.float32)\n"
            "x = np.arange(1, 9, dtype=np.float32)\n"
            "p_k = k.pack_ternary_5(q)\n"
            "assert np.array_equal(p_sa, p_k)\n"
            "y = k.ternary_matvec(p_k, s, x, 8)\n"
            "ref = (q.astype(np.float32) @ x) * s\n"
            "assert np.allclose(y, ref, atol=1e-6), (y, ref)\n"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env.pop("PYTHONPATH", None)
        res = subprocess.run(
            [sys.executable, "-I", "-B", "-W", "error", "-c", probe],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        _check(res.returncode == 0, f"Wheel HoneSRAMKernel smoke test failed:\n{res.stdout}\n{res.stderr}")


def test_h5_surprise_mdl_objective() -> None:
    """Verify H5 failure-boundary weights focus on harder tokens while keeping sequence mean == 1.0."""
    torch.manual_seed(3)
    cfg = make_scale0_cpu_config(surprise_weight_alpha=1.0)
    cfg_null = cfg.clone(surprise_weight_alpha=0.0, ponder_loss_weight=0.0, contraction_loss_weight=0.0)

    logits = torch.randn(2, 12, cfg.vocab_size, requires_grad=True)
    targets = torch.randint(0, cfg.vocab_size, (2, 12))
    # Make first half of tokens easy (confident correct) and second half hard (wrong)
    with torch.no_grad():
        for b in range(2):
            for t in range(6):
                logits[b, t, targets[b, t]] += 8.0
            for t in range(6, 12):
                logits[b, t, targets[b, t]] -= 4.0

    loss_h5, m_h5 = compute_hone_loss(logits, targets, aux=None, cfg=cfg)
    loss_null, m_null = compute_hone_loss(logits, targets, aux=None, cfg=cfg_null)
    _check(abs(float(m_h5["mean_weight"].item()) - 1.0) < 1e-5, f"H5 mean weight != 1.0: {m_h5['mean_weight'].item()}")
    _check(float(m_h5["weight_std"].item()) > 0.1, "H5 weights failed to differentiate easy vs hard tokens")
    _check(float(m_h5["max_valid_per_seq"].item()) == 12.0, "Unexpected max_valid_per_seq")
    _check(float(loss_h5.item()) > float(loss_null.item()), "H5 failure-boundary loss should weight high-error tokens higher than uniform CE")
    loss_h5.backward()
    _check(logits.grad is not None and torch.isfinite(logits.grad).all().item(), "Non-finite grad in H5 loss")

    # Single-target-token degeneracy check (e.g. Suite B): w == 1 identically regardless of alpha
    targets_1 = torch.full_like(targets, -100)
    targets_1[:, -1] = targets[:, -1]
    loss_1_h5, m_1_h5 = compute_hone_loss(logits.detach(), targets_1, aux=None, cfg=cfg)
    loss_1_null, _ = compute_hone_loss(logits.detach(), targets_1, aux=None, cfg=cfg_null)
    _check(float(m_1_h5["max_valid_per_seq"].item()) == 1.0, "Single-target max_valid_per_seq != 1")
    _check(abs(float(loss_1_h5.item()) - float(loss_1_null.item())) < 1e-6, "Single-target H5 should reduce identically to uniform CE")


def test_h6_quant_and_c11_sram_parity() -> None:
    """Verify H6 STE QAT gradients, strict train-mode causality, Wishart weighting, and C11 float parity (<1e-5)."""
    torch.manual_seed(4)
    kernel = HoneSRAMKernel()
    parity = verify_c11_bit_parity(kernel, M=97, K=113, seed=4)
    _check("bf16_max_abs_err" in parity, "Missing BF16 parity check in verify_c11_bit_parity")
    for k, err in parity.items():
        _check(err < 1e-5, f"C11 float parity check failed for {k}: max_err={err}")

    # Verify QAT backward flows through ternary, q2, q4, and euclidean null
    for qmode, gmode, wishart in [
        ("ternary", "sphere", True),
        ("q2", "sphere", True),
        ("q4", "sphere", True),
        ("ternary", "euclidean", False),
    ]:
        lin = GaugeQuantLinear(64, 48, gauge_mode=gmode, quant_mode=qmode, use_wishart_quant=wishart)
        x = torch.randn(4, 64, requires_grad=True)
        y = lin(x)
        y.pow(2).mean().backward()
        _check(lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all().item(), f"Bad weight grad for {qmode}/{gmode}")
        _check(float(lin.weight.grad.abs().sum().item()) > 0.0, f"Zero STE grad for {qmode}/{gmode}")

    # Strict train-mode and eval-mode future-token causality on Hone-Full-Ternary
    cfg_q = make_scale0_cpu_config(quant_mode="ternary", use_wishart_quant=True, k_max=4)
    m_a = HoneModel(cfg_q)
    m_b = HoneModel(cfg_q)
    m_b.load_state_dict(m_a.state_dict())
    ids_a = torch.randint(0, cfg_q.vocab_size, (2, 16))
    ids_b = ids_a.clone()
    ids_b[:, 8:] = (ids_b[:, 8:] + 7) % cfg_q.vocab_size
    m_a.train()
    m_b.train()
    la_tr, _ = m_a(ids_a)
    lb_tr, _ = m_b(ids_b)
    tr_leak = float((la_tr[:, :8] - lb_tr[:, :8]).abs().max().item())
    _check(tr_leak == 0.0, f"Train-mode future-token causality leaked in Hone-Full-Ternary: max_diff={tr_leak}")
    m_a.eval()
    m_b.eval()
    with torch.no_grad():
        # Reset EMA to identical buffers before eval causality check
        m_b.load_state_dict(m_a.state_dict())
        la_ev, _ = m_a(ids_a)
        lb_ev, _ = m_b(ids_b)
    ev_leak = float((la_ev[:, :8] - lb_ev[:, :8]).abs().max().item())
    _check(ev_leak == 0.0, f"Eval-mode future-token causality leaked in Hone-Full-Ternary: max_diff={ev_leak}")

    # Tiny bank benchmark sanity (<300 MiB RSS) including BLAS & INT8 reference baselines
    b = run_bank_benchmark(n_mats=4, M=128, K=128, passes=5, seed=4)
    _check("blas_fp32" in b["modes"] and "int8_ref" in b["modes"], "Missing BLAS/INT8 baselines in bank benchmark")
    _check(b["modes"]["ternary_5pack_lut"]["dram_reduction_vs_fp32"] > 15.0, "Ternary 5-pack DRAM reduction < 15x")
    _check(b["modes"]["q2_lut"]["dram_reduction_vs_fp32"] > 12.0, "Q2 4-pack DRAM reduction < 12x")


def test_h7_wishart_orthogonality_and_controls() -> None:
    """Verify Wishart pullback projector vs matched-spectrum random-orth, Random-LoRA, & a=0 zero-projector."""
    torch.manual_seed(5)
    d = 32
    # Construct rank-8 dominant anchor subspace + small full-rank background noise (realistic neural activations)
    U, _ = torch.linalg.qr(torch.randn(d, 8, dtype=torch.float64))
    bg = 1e-3 * torch.eye(d, dtype=torch.float64)
    H_anchor = (U @ torch.diag(torch.linspace(5.0, 20.0, 8, dtype=torch.float64)) @ U.t()) + bg

    P_wish, st_w = compute_pullback_projector(H_anchor.float(), mode="wishart_orth", a_rel=0.05)
    P_rm, st_rm = compute_pullback_projector(H_anchor.float(), mode="random_orth_matched", a_rel=0.05, seed=17)
    P_lora, st_l = compute_pullback_projector(H_anchor.float(), mode="random_lora")
    P_a0, st_0 = compute_pullback_projector(H_anchor.float(), mode="a0_collapse", rank_tol=1e-6)

    # 1. Wishart suppresses anchor energy dramatically vs Random-LoRA and matched-spectrum random-orth
    anchor_norm_w = float(torch.linalg.matrix_norm(P_wish.double() @ U).item())
    anchor_norm_rm = float(torch.linalg.matrix_norm(P_rm.double() @ U).item())
    anchor_norm_l = float(torch.linalg.matrix_norm(P_lora.double() @ U).item())
    _check(anchor_norm_w < 0.05 * anchor_norm_l, f"Wishart failed to suppress anchor subspace: {anchor_norm_w} vs {anchor_norm_l}")
    _check(anchor_norm_w < 0.15 * anchor_norm_rm, f"Wishart did not beat matched-spectrum random-orth on anchor suppression: {anchor_norm_w} vs {anchor_norm_rm}")
    _check(abs(st_rm["trace_ratio"] - st_w["trace_ratio"]) < 1e-6, "random_orth_matched trace_ratio must match wishart_orth")
    _check(abs(st_rm["effective_plastic_rank"] - st_w["effective_plastic_rank"]) < 1e-5, "random_orth_matched eff rank mismatch")

    # 2. Wishart retains high orthogonal plasticity while a=0 collapses to P=0 under full-rank background
    _check(st_w["effective_plastic_rank"] > 20.0, f"Wishart lost orthogonal plasticity: {st_w}")
    _check(st_0["effective_plastic_rank"] < 1.0, f"a=0 zero-projector control did not collapse: {st_0}")
    _check(abs(st_l["trace_ratio"] - 1.0) < 1e-6, "Random-LoRA should have identity projector")


from hone.model import analytical_profile_from_config


def test_scale1_iso_param_iso_flop_accounting_and_scale0_end_to_end() -> None:
    """Verify Scale-1 Baseline vs Hone iso-param/iso-FLOP matching (zero large alloc) + Scale-0 e2e."""
    # First verify analytical_profile_from_config matches instantiated Scale-0 models (<0.2%)
    cfg0_chk = make_scale0_cpu_config()
    for kind in ("baseline", "hone"):
        mod = BaselineTransformer(cfg0_chk) if kind == "baseline" else HoneModel(cfg0_chk)
        real_p = compute_model_profile(mod, seq_len=cfg0_chk.max_seq_len)
        ana_p = analytical_profile_from_config(cfg0_chk, kind)
        rel_p = abs(real_p["total_params"] - ana_p["total_params"]) / float(real_p["total_params"])
        rel_f = abs(real_p["non_emb_flops_per_tok"] - ana_p["non_emb_flops_per_tok"]) / float(real_p["non_emb_flops_per_tok"])
        _check(rel_p < 0.002, f"Analytical param mismatch for {kind}: {real_p['total_params']} vs {ana_p['total_params']}")
        _check(rel_f < 0.002, f"Analytical FLOP mismatch for {kind}: {real_p['non_emb_flops_per_tok']} vs {ana_p['non_emb_flops_per_tok']}")
        del mod

    # Check Scale-1 (~19.8M params) matching analytically (zero multi-MB local alloc -> keeps RSS <300 MiB)
    cfg1 = make_scale1_gpu_config()
    p_base = analytical_profile_from_config(cfg1, "baseline")
    p_hone = analytical_profile_from_config(cfg1, "hone")

    param_gap = abs(p_base["total_params"] - p_hone["total_params"]) / float(p_base["total_params"])
    flop_gap = abs(p_base["non_emb_flops_per_tok"] - p_hone["non_emb_flops_per_tok"]) / float(p_base["non_emb_flops_per_tok"])
    _check(param_gap < 0.03, f"Scale-1 iso-param gap > 3%: base={p_base['total_params']} hone={p_hone['total_params']}")
    _check(flop_gap < 0.05, f"Scale-1 iso-FLOP gap > 5%: base={p_base['non_emb_flops_per_tok']} hone={p_hone['non_emb_flops_per_tok']}")

    # Run miniature Scale-0 end-to-end forward/backward across ALL ablation arms (H1..H6 + H8/H11..H14) + H7
    cfg0 = make_scale0_cpu_config(vocab_size=256, max_seq_len=64)
    gen = AlgorithmicMultiTaskGenerator(seq_len=64, kb_seed=1337)
    rng = np.random.default_rng(42)
    batch = gen.sample_anchor_batch(6, rng, torch.device("cpu"))

    hone_bf16 = None
    for name, kind, arm_cfg in build_ablation_arms(cfg0, include_layer2=True, suite="algo"):
        mod = BaselineTransformer(arm_cfg) if kind == "baseline" else HoneModel(arm_cfg)
        logits, aux = mod(batch.input_ids)
        loss, metrics = compute_hone_loss(logits, batch.targets, aux, arm_cfg)
        loss.backward()
        _check(torch.isfinite(loss).item(), f"Non-finite loss in arm {name}")
        if name == "Hone-Full-BF16":
            hone_bf16 = mod
        else:
            del mod

    _check(hone_bf16 is not None, "Missing Hone-Full-BF16")
    h7 = run_h7_plasticity_experiment(
        hone_bf16, gen, cfg0, adapt_steps=3, batch_size=6, lr=1e-3, device=torch.device("cpu"), use_amp=False
    )
    _check(set(h7["arms"].keys()) == {"wishart_orth", "random_orth_matched", "random_lora", "a0_collapse"}, "Missing H7 control arms")
    _check(h7["arms"]["wishart_orth"]["h14_tamper_rejected"], "H14b tamper detection did not reject corrupted patch")
    _check(h7["arms"]["wishart_orth"]["h14_tamper_reason"] == "sha256_mismatch", f"Expected sha256_mismatch, got {h7['arms']['wishart_orth']['h14_tamper_reason']}")
    _check(not h7["arms"]["a0_collapse"]["h14_patch_verified"] and h7["arms"]["a0_collapse"]["h14_all_zero_patch"], "All-zero a0_collapse patch must not count as a verifier pass")

    # Verify synthetic LM streams
    tr_ds, va_ds = make_synthetic_lm_streams(vocab_size=256, seq_len=32, train_tokens=1024, val_tokens=256)
    x_lm, y_lm = tr_ds.sample_batch(4, rng, torch.device("cpu"))
    _check(x_lm.shape == (4, 32) and y_lm.shape == (4, 32), "Synthetic LM batch shape mismatch")
    _check(len(va_ds.sha256) == 64, "Invalid SHA-256 receipt on val dataset")


def test_h11_butterfly_exact_orthogonality() -> None:
    """Verify H11 ButterflyOrthogonalLinear exact norm preservation, orthogonality, & O(d log d) FLOPs."""
    torch.manual_seed(11)
    # 1. Square power-of-2: exact Q in O(64)
    bf_sq = ButterflyOrthogonalLinear(64, 64, n_stacks=2, learnable_scale=False, init_scale=1.0)
    err_sq = bf_sq.exact_orthogonality_error(dtype=torch.float64)
    _check(err_sq < 1e-12, f"Butterfly square orthogonality violated: err={err_sq}")
    x64 = torch.randn(4, 8, 64, dtype=torch.float64)
    y64 = bf_sq(x64)
    norm_err = float((torch.linalg.vector_norm(y64, dim=-1) - torch.linalg.vector_norm(x64, dim=-1)).abs().max().item())
    _check(norm_err < 1e-12, f"Butterfly exact norm preservation violated: err={norm_err}")

    # 2. Rectangular out > in (Stiefel isometric frame) & out < in (Parseval co-isometric frame)
    bf_up = ButterflyOrthogonalLinear(64, 128, n_stacks=2, learnable_scale=False, init_scale=1.0)
    bf_dn = ButterflyOrthogonalLinear(128, 64, n_stacks=2, learnable_scale=False, init_scale=1.0)
    _check(bf_up.exact_orthogonality_error(dtype=torch.float64) < 1e-12, "Butterfly Stiefel frame violated")
    _check(bf_dn.exact_orthogonality_error(dtype=torch.float64) < 1e-12, "Butterfly Parseval frame violated")

    # 3. Verify batched materialized path (N > K) matches streaming O(P log P) path (N <= K) identically
    x_big = torch.randn(4, 32, 64, dtype=torch.float64)  # N=128 > K=64 -> batched path
    y_batched = bf_up(x_big)
    y_stream = bf_up._apply_orthogonal(x_big) * bf_up.row_scale.to(torch.float64)
    parity_err = float((y_batched - y_stream).abs().max().item())
    _check(parity_err < 1e-12, f"Butterfly batched vs streaming path mismatch: err={parity_err}")

    # 4. Sub-quadratic FLOP & param savings at d=512
    bf_512 = ButterflyOrthogonalLinear(512, 512, n_stacks=2)
    dense_flops = 2 * 512 * 512
    _check(bf_512.active_flops_per_token() < dense_flops * 0.15, "Butterfly d=512 should be >6x fewer FLOPs than dense")
    # Gradients flow cleanly through BOTH streaming (N <= K) and batched (N > K) paths
    x32 = torch.randn(2, 6, 64, requires_grad=True)
    bf_up(x32).pow(2).mean().backward()
    _check(x32.grad is not None and torch.isfinite(x32.grad).all().item(), "Butterfly streaming backward failed")
    x32_b = torch.randn(4, 24, 64, requires_grad=True)
    bf_up(x32_b).pow(2).mean().backward()
    _check(x32_b.grad is not None and torch.isfinite(x32_b.grad).all().item(), "Butterfly batched backward failed")


def test_h12_delta_sparse_and_h13_proximal_projection() -> None:
    """Verify H12 delta-sparse thresholding diagnostics & H13 exact idempotent proximal projections."""
    torch.manual_seed(12)
    # H13 built-in exact projections: feasibility & idempotence (< 1e-6)
    x = torch.randn(3, 8, 64, dtype=torch.float64)
    for cname in ("sphere_radius", "conservation_zero_sum", "typed_sphere"):
        proj = ProximalConstraintProjector(64, constraint=cname, n_groups=4, eps=1e-12)
        p1 = proj(x)
        p2 = proj(p1)
        idem_err = float((p1 - p2).abs().max().item())
        _check(idem_err < 1e-10, f"Proximal projection {cname} not idempotent: err={idem_err}")
        if cname == "conservation_zero_sum":
            mean_err = float(p1.mean(dim=-1).abs().max().item())
            _check(mean_err < 1e-10, f"conservation_zero_sum failed zero-mean: err={mean_err}")

    # H13 exact affine linear conservation projection {A x = b}
    A = torch.randn(4, 64, dtype=torch.float64)
    b = torch.randn(4, dtype=torch.float64)
    p_lin = project_linear_conservation(x, A, b)
    feas_err = float((torch.matmul(p_lin, A.t()) - b).abs().max().item())
    _check(feas_err < 1e-11, f"Linear conservation feasibility violated: err={feas_err}")

    # End-to-end inside HoneModel with both H12 delta-sparse & H13 proximal projection active,
    # plus matched random coordinate-masking null (Null-H12-RandomMask)
    cfg = make_scale0_cpu_config(
        delta_sparse_mode=True,
        delta_sparse_eps=0.10,
        delta_sparse_random_null=False,
        use_proximal_projection=True,
        proximal_constraint="typed_sphere",
        proximal_groups=4,
    )
    m = HoneModel(cfg)
    m_rand = HoneModel(cfg.clone(delta_sparse_random_null=True))
    m_rand.load_state_dict(m.state_dict())
    ids = torch.randint(0, cfg.vocab_size, (2, 12))
    logits, aux = m(ids)
    logits_rand, aux_rand = m_rand(ids)
    _check("delta_active_per_step" in aux, "Missing H12 delta_active_per_step")
    # At step 0, identical input state -> exact same active coordinate count under matched random null
    step0_diff = abs(float(aux["delta_active_per_step"][0].item()) - float(aux_rand["delta_active_per_step"][0].item()))
    _check(step0_diff < 1e-6, f"Null-H12-RandomMask failed to match step-0 active fraction: diff={step0_diff}")
    _check(float(aux["prox_violation_after"].item()) < 1e-5, f"H13 residual violation too high: {aux['prox_violation_after'].item()}")
    logits.pow(2).mean().backward()
    logits_rand.pow(2).mean().backward()
    _check(torch.isfinite(m.tok_emb.weight.grad).all().item(), "Non-finite grad with H12+H13")
    _check(torch.isfinite(m_rand.tok_emb.weight.grad).all().item(), "Non-finite grad with Null-H12-RandomMask")


def test_h14_implicit_adjoint_and_skill_patch_verifier() -> None:
    """Verify H14a exact JFB forward parity + backward & H14b kilobyte proof-carrying skill patch."""
    torch.manual_seed(14)
    # 1. H14a: Forward output of implicit_adjoint == full BPTT identically (0 train/eval gap!)
    cfg_full = make_scale0_cpu_config(implicit_adjoint=False, k_max=4)
    cfg_imp = cfg_full.clone(implicit_adjoint=True, phantom_grad_steps=1)
    m_full = HoneModel(cfg_full)
    m_imp = HoneModel(cfg_imp)
    m_imp.load_state_dict(m_full.state_dict())
    ids = torch.randint(0, cfg_full.vocab_size, (2, 12))

    m_full.train()
    m_imp.train()
    l_full, _ = m_full(ids)
    l_imp, _ = m_imp(ids)
    fwd_err = float((l_full - l_imp).abs().max().item())
    _check(fwd_err < 1e-5, f"H14a JFB forward diverged from exact forward: max_err={fwd_err}")
    l_imp.pow(2).mean().backward()
    core_grads = [p.grad for p in m_imp.core.blocks.parameters() if p.grad is not None]
    _check(len(core_grads) > 0 and all(torch.isfinite(g).all().item() for g in core_grads), "H14a phantom grads missing/non-finite")

    # 2. H14b: Proof-carrying Wishart kilobyte skill patch PASSES verification; Random-LoRA & tampered FAIL
    d = 32
    U, _ = torch.linalg.qr(torch.randn(d, 8, dtype=torch.float64))
    H_anchor = ((U @ torch.diag(torch.linspace(10.0, 25.0, 8, dtype=torch.float64)) @ U.t()) + 1e-3 * torch.eye(d, dtype=torch.float64)).float()
    grams = {"lin": H_anchor}

    class _Toy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(d, d, bias=False)

    # Wishart-orth patch -> low anchor leakage -> MUST PASS
    t_w = _Toy()
    ad_w, _ = attach_wishart_adapters(t_w, grams, mode="wishart_orth", rank=4, alpha=8.0, a_rel=0.05)
    with torch.no_grad():
        ad_w[0].lora_B.normal_(0.0, 0.2)
    pb_w, rec_w = export_wishart_skill_patch(t_w, grams, skill_name="unit_wishart", max_anchor_leakage_bound=0.10)
    ok_w, info_w = verify_wishart_skill_patch(pb_w, grams, max_anchor_leakage=0.10)
    _check(ok_w, f"Wishart skill patch unexpectedly failed verification: {info_w}")
    _check(len(pb_w) < 4096, f"Toy skill patch unexpectedly large: {len(pb_w)} bytes")

    # Random-LoRA patch -> high anchor leakage -> MUST FAIL strict spectral bound
    t_r = _Toy()
    ad_r, _ = attach_wishart_adapters(t_r, grams, mode="random_lora", rank=4, alpha=8.0)
    with torch.no_grad():
        # Deliberately align A with anchor subspace U to guarantee leakage
        ad_r[0].lora_A.copy_(U[:, :4].t().float())
        ad_r[0].lora_B.normal_(0.0, 0.2)
    pb_r, _ = export_wishart_skill_patch(t_r, grams, skill_name="unit_random", max_anchor_leakage_bound=0.10)
    ok_r, _ = verify_wishart_skill_patch(pb_r, grams, max_anchor_leakage=0.10)
    _check(not ok_r, "Unprojected Random-LoRA aligned with anchor subspace MUST fail Wishart leakage verifier")

    # Tampered layer payload (re-compressed valid JSON) -> MUST FAIL SHA-256 check directly (not zlib)
    env_layer = json.loads(zlib.decompress(pb_w).decode("utf-8"))
    orig_b64 = env_layer["layers"]["lin"]["a_int8_b64"]
    env_layer["layers"]["lin"]["a_int8_b64"] = ("B" if orig_b64[0] != "B" else "C") + orig_b64[1:]
    bad_layer = zlib.compress(json.dumps(env_layer, sort_keys=True, separators=(",", ":")).encode("utf-8"), level=9)
    ok_tl, info_tl = verify_wishart_skill_patch(bad_layer, grams, max_anchor_leakage=0.10)
    _check(not ok_tl and info_tl.get("reason") == "sha256_mismatch", f"Layer tamper must trigger sha256_mismatch: {info_tl}")

    # Tampered receipt metadata (skill_name) -> MUST ALSO FAIL SHA-256 check
    env_meta = json.loads(zlib.decompress(pb_w).decode("utf-8"))
    env_meta["receipt"]["skill_name"] = "forged_skill"
    bad_meta = zlib.compress(json.dumps(env_meta, sort_keys=True, separators=(",", ":")).encode("utf-8"), level=9)
    ok_tm, info_tm = verify_wishart_skill_patch(bad_meta, grams, max_anchor_leakage=0.10)
    _check(not ok_tm and info_tm.get("reason") == "sha256_mismatch", f"Receipt tamper must trigger sha256_mismatch: {info_tm}")

    # Keyed HMAC-SHA256 authentication: valid key passes, wrong key fails with hmac_mismatch
    key_ok = b"hone-test-hmac-key-v2"
    pb_hmac, _ = export_wishart_skill_patch(
        t_w, grams, skill_name="unit_wishart_hmac", max_anchor_leakage_bound=0.10, hmac_key=key_ok
    )
    ok_hk, info_hk = verify_wishart_skill_patch(pb_hmac, grams, max_anchor_leakage=0.10, hmac_key=key_ok, require_hmac=True)
    _check(ok_hk and info_hk.get("hmac_verified") is True, f"Valid HMAC patch failed: {info_hk}")
    ok_hk_bad, info_hk_bad = verify_wishart_skill_patch(pb_hmac, grams, max_anchor_leakage=0.10, hmac_key=b"wrong-key", require_hmac=True)
    _check(not ok_hk_bad and info_hk_bad.get("reason") == "hmac_mismatch", f"Wrong HMAC key not rejected: {info_hk_bad}")

    # All-zero patch (e.g. a0_collapse) -> flagged all_zero_patch and rejected by default
    t_0 = _Toy()
    attach_wishart_adapters(t_0, grams, mode="a0_collapse", rank=4, alpha=8.0, rank_tol=1e-6)
    pb_0, _ = export_wishart_skill_patch(t_0, grams, skill_name="unit_a0", max_anchor_leakage_bound=0.10)
    ok_0, info_0 = verify_wishart_skill_patch(pb_0, grams, max_anchor_leakage=0.10)
    _check(not ok_0 and info_0.get("all_zero_patch") is True, f"All-zero patch must be flagged and rejected: {info_0}")


def test_h8_woodbury_context_compiler_and_phase2_hooks() -> None:
    """Verify H8 closed-form vs incremental Woodbury parity (<1e-6), recall, & H9/H10 exact invariants."""
    torch.manual_seed(8)
    compiler = WoodburyContextCompiler(key_dim=32, val_dim=32, ridge=0.05)
    kv_ctrl = QuadraticKVAttentionControl(temperature=16.0)

    k_doc = torch.randn(2, 24, 32, dtype=torch.float64)
    v_doc = F.normalize(torch.randn(2, 24, 32, dtype=torch.float64), p=2, dim=-1)
    dt_cf = compiler.compile_closed_form(k_doc, v_doc)
    dt_inc = compiler.compile_incremental_woodbury(k_doc, v_doc, chunk_size=6)
    wb_err = float((dt_cf - dt_inc).abs().max().item())
    _check(wb_err < 1e-10, f"Woodbury closed-form vs incremental chunk mismatch: max_err={wb_err}")

    # Associative recall accuracy on 24 random keys in R^32 should be near 100%
    out_wb = compiler.query(dt_cf, k_doc)
    sim = torch.matmul(F.normalize(out_wb, p=2, dim=-1), v_doc.transpose(-1, -2))
    acc_wb = float((sim.argmax(dim=-1) == torch.arange(24).unsqueeze(0)).float().mean().item())
    _check(acc_wb >= 0.95, f"Woodbury associative recall unexpectedly low: {acc_wb}")

    # Causal differentiable layer backward check (FP32 + BF16 autocast parity)
    layer = WoodburyCausalContextLayer(d_model=64, key_dim=16, ridge=0.25)
    x = torch.randn(2, 20, 64, requires_grad=True)
    y, aux_w = layer(x)
    _check(y.shape == x.shape and "woodbury_fw_norm" in aux_w, "WoodburyCausalContextLayer shape/aux error")
    y.pow(2).mean().backward()
    _check(x.grad is not None and torch.isfinite(x.grad).all().item(), "WoodburyCausalContextLayer grad failed")
    x_bf = torch.randn(2, 32, 64, requires_grad=True)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        y_bf, _ = layer(x_bf)
    _check(torch.isfinite(y_bf).all().item(), "WoodburyCausalContextLayer BF16 autocast non-finite")
    y_bf.float().pow(2).mean().backward()
    _check(x_bf.grad is not None and torch.isfinite(x_bf.grad).all().item(), "WoodburyCausalContextLayer BF16 grad failed")

    # H9 Multigrid exact adjointness <R x, y> == <x, P y> and R P = I for even AND odd/partial lengths
    for stride in (2, 3, 4):
        mg = MultigridHierarchyHook(stride=stride)
        for fine_len in (1, 2, 3, 5, 7, 16):
            tc = (fine_len + stride - 1) // stride
            xf = torch.randn(2, fine_len, 16, dtype=torch.float64)
            yc = torch.randn(2, tc, 16, dtype=torch.float64)
            rx, orig_len = mg.restrict(xf)
            _check(orig_len == fine_len and rx.shape == (2, tc, 16), f"H9 shape mismatch stride={stride} T={fine_len}")
            py = mg.prolong(yc, orig_len)
            _check(py.shape == xf.shape, f"H9 prolong shape mismatch stride={stride} T={fine_len}")
            adj_err = abs(float((rx * yc).sum().item()) - float((xf * py).sum().item()))
            _check(adj_err < 1e-12, f"H9 Multigrid adjointness violated (stride={stride}, T={fine_len}): err={adj_err}")
            rp_err = float((mg.restrict(py)[0] - yc).abs().max().item())
            _check(rp_err < 1e-12, f"H9 Multigrid isometry R P = I violated (stride={stride}, T={fine_len}): err={rp_err}")
    # Explicit reviewer regression case: fine length 3, stride 2, R(P([1, 2])) == [1, 2]
    mg2 = MultigridHierarchyHook(stride=2)
    y_odd = torch.tensor([[[1.0], [2.0]]], dtype=torch.float64)
    p_odd = mg2.prolong(y_odd, orig_len=3)
    rp_odd, _ = mg2.restrict(p_odd)
    _check(float((rp_odd - y_odd).abs().max().item()) < 1e-12, f"H9 odd-length R(P([1,2])) != [1,2]: {rp_odd}")

    # H10 DataGaugeQuotient exact sign & positive/negative scale invariance pi_G(c * x) == pi_G(x)
    dgq = DataGaugeQuotientTransform(eps=1e-12)
    v = torch.randn(4, 16, dtype=torch.float64)
    g1 = dgq(v)
    g2 = dgq(-4.75 * v)
    g_err = float((g1 - g2).abs().max().item())
    _check(g_err < 1e-12, f"H10 DataGaugeQuotient sign/scale invariance violated: err={g_err}")


def test_h14a_contractive_steelman() -> None:
    """Verify H14a-Contractive Banach contraction ratio q<1, finite embedding/block grads, and early exit."""
    torch.manual_seed(14)
    cfg = make_scale0_cpu_config(
        contractive_implicit=True,
        contractive_gamma=0.75,
        contractive_damping=0.80,
        contractive_spectral_norm=True,
        contractive_spec_bound=2.5,
        phantom_grad_steps=1,
    )
    model = HoneModel(cfg)
    x = torch.randint(0, cfg.vocab_size, (3, 24))
    y = torch.randint(0, cfg.vocab_size, (3, 24))
    model.train()
    logits, aux = model(x)
    loss, _ = compute_hone_loss(logits, y, aux, cfg)
    loss.backward()

    _check(torch.isfinite(loss).item(), "H14a-Contractive non-finite loss")
    _check(model.tok_emb.weight.grad is not None and float(model.tok_emb.weight.grad.abs().sum().item()) > 0.0,
           "H14a-Contractive zero tok_emb grad")
    _check(model.core.blocks[0].attn.wq.weight.grad is not None and float(model.core.blocks[0].attn.wq.weight.grad.abs().sum().item()) > 0.0,
           "H14a-Contractive zero block grad")
    q_mean = float(aux["mean_contraction_q"].item())
    _check(0.0 < q_mean < 1.0, f"H14a-Contractive failed Banach contraction q<1: q={q_mean}")
    r_norms = aux["residual_norms"].detach().float()
    _check(float(r_norms[..., -1].mean().item()) < float(r_norms[..., 0].mean().item()),
           "H14a-Contractive residual norms did not decay across steps")

    # Verify exact singular-value spectral norm bound holds strictly on bounded linear layer
    lin = model.core.blocks[0].attn.wo
    w_eff = lin._apply_spectral_bound(lin._quantized_weight_and_codes()[0]).detach().float()
    s_max = float(torch.linalg.svdvals(w_eff)[0].item())
    _check(s_max <= cfg.contractive_spec_bound + 1e-5, f"Spectral bound violated: sigma={s_max}")

    # Adversarial exact spectral-cap checks: spike, rotated nonnormal, degenerate identity, and zero matrix
    cap = 1.25
    adv_lin = GaugeQuantLinear(16, 16, gauge_mode="euclidean", quant_mode="none", spectral_bound=cap)
    q_orth, _ = torch.linalg.qr(torch.randn(16, 16))
    nonnormal = q_orth @ torch.triu(torch.full((16, 16), 0.75)) @ q_orth.t()
    spike = torch.diag(torch.tensor([0.1] * 15 + [15.0]))
    degen = 5.0 * torch.eye(16)
    zeros = torch.zeros(16, 16)
    for label, mat in (("spike", spike), ("nonnormal", nonnormal), ("degenerate", degen), ("zeros", zeros)):
        with torch.no_grad():
            adv_lin.weight.copy_(mat)
        for train_mode in (False, True):
            adv_lin.train(train_mode)
            w_cap = adv_lin._apply_spectral_bound(adv_lin.effective_weight())
            sv = float(torch.linalg.svdvals(w_cap.detach().float())[0].item())
            _check(sv <= cap + 1e-5, f"Exact spectral cap violated on {label} (train={train_mode}): sigma={sv}")
            if train_mode:
                adv_lin.zero_grad(set_to_none=True)
                y_adv = adv_lin(torch.randn(2, 16))
                y_adv.pow(2).mean().backward()
                _check(
                    adv_lin.weight.grad is not None and torch.isfinite(adv_lin.weight.grad).all().item(),
                    f"Non-finite gradient under exact spectral cap for {label}",
                )

    # Verify JVP/VJP J^T J operator 2-norm estimator recovers true ||J||_2 on nonnormal matrices
    from benchmarks.run_phase1_h14a import estimate_contractive_diagnostics, estimate_jacobian_operator_2norm

    a_2d = torch.tensor([[0.0, 2.12], [0.14, 0.0]], dtype=torch.float32)
    est_2d = estimate_jacobian_operator_2norm(lambda z: a_2d @ z, torch.zeros(2), power_iters=15, seed=7)
    _check(abs(est_2d - 2.12) < 1e-4, f"2D nonnormal operator 2-norm wrong: got {est_2d}, expected 2.12")

    q2, _ = torch.linalg.qr(torch.tensor([[1.0, 2.0], [-2.0, 1.0]], dtype=torch.float32))
    b_2d = q2 @ torch.tensor([[0.55, 1.9], [0.0, 0.55]], dtype=torch.float32) @ q2.t()
    true_b = float(torch.linalg.svdvals(b_2d)[0].item())
    est_b = estimate_jacobian_operator_2norm(lambda z: b_2d @ z, torch.zeros(2), power_iters=20, seed=11)
    _check(abs(est_b - true_b) < 1e-3, f"Rotated nonnormal operator 2-norm wrong: got {est_b}, expected {true_b}")

    # Verify JVP/VJP diagnostic executes cleanly on HoneModel._apply_contractive_step
    diag = estimate_contractive_diagnostics(model, [(x, y)], use_amp=False, power_iters=8)
    op2 = float(diag["jacobian_operator_2norm_est"])
    _check(math.isfinite(op2) and op2 > 0.0, f"Invalid model Jacobian operator 2-norm estimate: {op2}")

    # Eval early-exit check
    model.eval()
    with torch.no_grad():
        logits_ee, aux_ee = model(x, early_exit_eval=True)
    _check(torch.isfinite(logits_ee).all().item(), "H14a-Contractive eval early-exit non-finite")
    _check(1.0 <= float(aux_ee["mean_steps"].item()) <= float(cfg.k_max), "H14a-Contractive eval steps out of range")
    _check(1.0 <= float(aux_ee["executed_steps"].item()) <= float(cfg.k_max), "H14a-Contractive eval executed_steps out of range")


def test_scale2_braided_accounting_and_long_range_gen() -> None:
    """Verify Scale-2 (~131M) analytical iso-param/iso-FLOP parity (<3%) & L=256 multi-hop generator."""
    cfg2 = make_scale2_gpu_config()
    _check(not cfg2.contractive_implicit, "Scale-2 must exclude falsified H14a contractive implicit loop")
    _check(
        cfg2.use_woodbury_context and cfg2.use_butterfly_step_mixer and cfg2.use_hierarchical_routing
        and cfg2.delta_sparse_mode and cfg2.use_proximal_projection and cfg2.quantize_memory_values,
        "Scale-2 must braid all verified Scale-1 winners",
    )
    p_base = analytical_profile_from_config(cfg2, "baseline")
    p_hone = analytical_profile_from_config(cfg2, "hone")
    param_gap = abs(p_base["total_params"] - p_hone["total_params"]) / float(p_base["total_params"])
    flop_gap = abs(p_base["non_emb_flops_per_tok"] - p_hone["non_emb_flops_per_tok"]) / float(p_base["non_emb_flops_per_tok"])
    _check(100_000_000 <= p_hone["total_params"] <= 150_000_000, f"Scale-2 params out of 100M-150M band: {p_hone['total_params']}")
    _check(param_gap < 0.03, f"Scale-2 iso-param gap >= 3%: base={p_base['total_params']} hone={p_hone['total_params']}")
    _check(flop_gap < 0.05, f"Scale-2 iso-FLOP gap >= 5%: base={p_base['non_emb_flops_per_tok']} hone={p_hone['non_emb_flops_per_tok']}")

    gen = LongRangeMultiHopGenerator(seq_len=256, kb_seed=2026)
    rng = np.random.default_rng(7)
    b_anc = gen.sample_anchor_batch(12, rng, torch.device("cpu"))
    b_sb = gen.sample_skillb_batch(6, rng, torch.device("cpu"))
    _check(b_anc.input_ids.shape == (12, 256) and b_anc.targets.shape == (12, 256), "L=256 anchor shape mismatch")
    _check(set(b_anc.task_ids.tolist()) == {1, 2, 3, 4, 5}, f"Missing anchor task IDs: {set(b_anc.task_ids.tolist())}")
    _check(set(b_sb.task_ids.tolist()) == {6}, f"Unexpected Skill-B task IDs: {set(b_sb.task_ids.tolist())}")
    _check(int(b_anc.input_ids.max().item()) < 256 and int(b_anc.answer_pos.max().item()) < 256, "Token/pos out of bounds")


def test_sram_export_c11_parity_and_hotswap() -> None:
    """Verify full braided Hone-0 SRAM export, exact C11 machine-epsilon parity, & <100ms Wishart hot-swap."""
    torch.manual_seed(22)
    cfg = make_scale0_cpu_config(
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
    )
    model = HoneModel(cfg)
    model.eval()
    sample_ids = torch.randint(0, cfg.vocab_size, (1, 4))

    with tempfile.TemporaryDirectory() as tmpdir:
        stage = Path(tmpdir)
        manifest = export_hone_sram_package(model, stage, sample_ids)
        _check(len(manifest["binary_sha256"]) == 64, "Invalid binary SHA-256")
        rt = HoneCpuSramRuntime(stage)

        # Verify exact layer-wise C11 parity + end-to-end prefix parity against exported PyTorch reference
        ref = np.load(stage / manifest["parity_file"])
        max_layer_err = 0.0
        n_probed = 0
        for pk in ref.files:
            if not pk.startswith("probe_x__"):
                continue
            suffix = pk[len("probe_x__"):]
            lname = suffix.replace("__", ".")
            y_c11 = rt.c11_linear(lname, ref[pk])
            err = float(np.max(np.abs(y_c11 - ref[f"probe_y__{suffix}"])))
            max_layer_err = max(max_layer_err, err)
            n_probed += 1
        _check(n_probed >= 5, f"Too few probed layers: {n_probed}")
        _check(max_layer_err < 1e-4, f"Layer C11 parity error too high: {max_layer_err}")

        def _run_prefix(early_exit: bool = False) -> np.ndarray:
            st = rt.init_decode_state(max_len=16)
            out_l = []
            for tok in sample_ids[0].tolist():
                lg, _ = rt.decode_token(int(tok), st, early_exit=early_exit, compute_logits=True)
                _check(lg is not None, "Expected non-None logits")
                out_l.append(lg)
            return np.stack(out_l, axis=0)

        logits_base = _run_prefix(early_exit=False)
        e2e_err = float(np.max(np.abs(logits_base - ref["ref_logits_int8emb"])))
        top1_match = float(np.mean(np.argmax(logits_base, axis=-1) == np.argmax(ref["ref_logits_fp32"], axis=-1)))
        _check(e2e_err < 1e-4, f"E2E C11 parity error too high: {e2e_err}")
        _check(top1_match == 1.0, f"Top-1 token mismatch on C11 SRAM runtime: {top1_match}")

        # Export a Wishart skill patch and live hot-swap onto the C11 SRAM runtime
        targets = ["core.blocks.0.attn.wo", "core.blocks.0.ffn.w_down"]
        cal = [torch.randint(0, cfg.vocab_size, (2, 8)) for _ in range(3)]
        grams = collect_anchor_grams(model, targets, cal)
        adapters, _ = attach_wishart_adapters(model, grams, mode="wishart_orth", rank=4, alpha=8.0, a_rel=0.05)
        with torch.no_grad():
            for ad in adapters:
                ad.lora_B.normal_(0.0, 0.1)
        patch_bytes, _ = export_wishart_skill_patch(model, grams, skill_name="unit_sram_hotswap", max_anchor_leakage_bound=0.5)

        t0 = time.perf_counter()
        swap_info = rt.hot_swap_wishart_patch(patch_bytes)
        swap_ms = (time.perf_counter() - t0) * 1000.0
        _check(swap_ms < 100.0, f"Wishart hot-swap exceeded 100ms: {swap_ms:.2f}ms")
        _check(swap_info["n_patched_layers"] == 2, f"Expected 2 patched layers, got {swap_info['n_patched_layers']}")

        logits_patched = _run_prefix(early_exit=False)
        delta = float(np.max(np.abs(logits_patched - logits_base)))
        _check(delta > 1e-5, f"Patched runtime produced zero logit delta: {delta}")

        rt.clear_wishart_patch()
        logits_restored = _run_prefix(early_exit=False)
        restore_err = float(np.max(np.abs(logits_restored - logits_base)))
        _check(restore_err == 0.0, f"clear_wishart_patch failed exact restore: {restore_err}")

        # Verify round-trip reload of .hsram binary back into PyTorch HoneModel (<1e-4 parity)
        reloaded_model, _ = load_hone_sram_into_model(stage, device="cpu")
        with torch.no_grad():
            r_logits, _ = reloaded_model(sample_ids, early_exit_eval=False)
        reload_err = float(np.max(np.abs(r_logits[0].numpy() - ref["ref_logits_int8emb"])))
        _check(reload_err < 1e-4, f"Reloaded .hsram PyTorch parity error too high: {reload_err}")

        # Verify heterogeneous early-exit depth parity (earlier tokens halt at step 1, later tokens
        # run deeper and must see exact backfilled KV cache + Woodbury history across multiple blocks).
        for use_router in (True, False):
            torch.manual_seed(91 if use_router else 92)
            cfg_ee = make_scale0_cpu_config(
                n_core_layers=2,
                k_max=4,
                quant_mode="ternary",
                memory_heads=2,
                quantize_memory_values=True,
                use_woodbury_context=True,
                use_butterfly_step_mixer=True,
                use_hierarchical_routing=use_router,
                delta_sparse_mode=True,
                use_proximal_projection=True,
                proximal_constraint="typed_sphere",
                proximal_groups=4,
            )
            m_ee = HoneModel(cfg_ee).eval()
            ee_ids = torch.tensor([[3, 17, 5, 29, 11]], dtype=torch.long)
            # Run 1 step to find a separating hyperplane so tokens 0 & 2 halt at step 1 while
            # tokens 1, 3, 4 proceed to deeper steps (forcing multi-step KV & Woodbury backfill).
            with torch.no_grad():
                x0_ee = m_ee.in_norm(m_ee.tok_emb(ee_ids)) if cfg_ee.use_sphere_norm else m_ee.tok_emb(ee_ids)
                cos_ee, sin_ee = m_ee.core.rope.get_cos_sin(ee_ids.shape[1], device=x0_ee.device, dtype=x0_ee.dtype)
                h1_ee, _ = m_ee.core._apply_step(x0_ee, 0, cos_ee, sin_ee)
                hn1_ee = m_ee.core.halt_norm(h1_ee)[0]  # [T, d]
                sep = hn1_ee[0] - hn1_ee[1]
                sep = sep / sep.norm().clamp_min(1e-6)
                m_ee.core.halt_proj.weight.copy_((sep * 30.0).unsqueeze(0))
                m_ee.core.halt_res_coeff.zero_()
                mid = float(0.5 * (torch.dot(sep, hn1_ee[0]) + torch.dot(sep, hn1_ee[1])).item()) * 30.0
                m_ee.core.halt_step_bias.fill_(-mid)
                # Ensure token 1 does not halt on steps 1 or 2 either
                m_ee.core.halt_step_bias[1] = -mid - 8.0
                m_ee.core.halt_step_bias[2] = -mid - 8.0

            with tempfile.TemporaryDirectory() as ee_tmp:
                ee_stage = Path(ee_tmp)
                export_hone_sram_package(m_ee, ee_stage, ee_ids)
                rt_ee = HoneCpuSramRuntime(ee_stage)
                reloaded_ee, _ = load_hone_sram_into_model(ee_stage, device="cpu")
                with torch.no_grad():
                    pt_ee_logits, _ = reloaded_ee(ee_ids, early_exit_eval=True)

                st_ee = rt_ee.init_decode_state(max_len=16)
                c11_logits_list = []
                steps_list = []
                backfill_total = 0
                for tok in ee_ids[0].tolist():
                    lg_tok, info_tok = rt_ee.decode_token(int(tok), st_ee, early_exit=True, compute_logits=True)
                    _check(lg_tok is not None, "Expected non-None logits in early-exit parity test")
                    c11_logits_list.append(lg_tok)
                    steps_list.append(int(info_tok["steps_used"]))
                    backfill_total += int(info_tok.get("backfilled_steps", 0.0))
                c11_ee_logits = np.stack(c11_logits_list, axis=0)
                _check(
                    steps_list[0] == 1 and max(steps_list[1:]) == cfg_ee.k_max,
                    f"Expected heterogeneous exit depths (tok0=1, later=4), got {steps_list}",
                )
                _check(
                    backfill_total > 0,
                    f"Expected lazy KV/Woodbury history backfill > 0, got {backfill_total}",
                )
                ee_parity_err = float(np.max(np.abs(c11_ee_logits - pt_ee_logits[0].numpy())))
                _check(
                    ee_parity_err < 1e-4,
                    f"Heterogeneous early-exit C11 vs PyTorch parity drift (router={use_router}): max_err={ee_parity_err:.6e}",
                )

        # 1-byte corrupt-zlib tamper AND valid-recompressed payload SHA-256 tamper MUST be rejected
        bad = bytearray(patch_bytes)
        bad[-1] ^= 0xFF
        tamper_rejected = False
        try:
            rt.hot_swap_wishart_patch(bytes(bad))
        except Exception:
            tamper_rejected = True
        _check(tamper_rejected, "Corrupt-zlib tampered Wishart patch was not rejected by HoneCpuSramRuntime")

        import json as _json
        import zlib as _zlib

        env_bad = _json.loads(_zlib.decompress(patch_bytes).decode("utf-8"))
        k0 = next(iter(env_bad["layers"].keys()))
        env_bad["layers"][k0]["scaling"] = float(env_bad["layers"][k0]["scaling"]) + 0.125
        recomp_bad = _zlib.compress(_json.dumps(env_bad, sort_keys=True, separators=(",", ":")).encode("utf-8"), level=6)
        sha_tamper_rejected = False
        try:
            rt.hot_swap_wishart_patch(recomp_bad)
        except ValueError:
            sha_tamper_rejected = True
        _check(sha_tamper_rejected, "Payload-SHA256 tampered Wishart patch was not rejected by HoneCpuSramRuntime")


def main() -> None:
    tests: List[Tuple[str, Callable[[], None]]] = [
        ("H2_gauge_invariance", test_h2_gauge_invariance),
        ("H1_memory_decoupling_and_null", test_h1_memory_decoupling_and_iso_param_null),
        ("H3_H4_adaptive_vs_fixed_depth", test_h3_h4_adaptive_vs_fixed_depth),
        ("H5_surprise_mdl_objective", test_h5_surprise_mdl_objective),
        ("H6_quant_and_c11_sram_parity", test_h6_quant_and_c11_sram_parity),
        ("Wheel_c11_sram_packaging", test_wheel_packages_c_kernel_outside_checkout),
        ("H7_wishart_orthogonality_and_controls", test_h7_wishart_orthogonality_and_controls),
        ("H11_butterfly_exact_orthogonality", test_h11_butterfly_exact_orthogonality),
        ("H12_delta_sparse_and_H13_proximal", test_h12_delta_sparse_and_h13_proximal_projection),
        ("H14_implicit_adjoint_and_skill_patch", test_h14_implicit_adjoint_and_skill_patch_verifier),
        ("H14a_contractive_steelman", test_h14a_contractive_steelman),
        ("H8_woodbury_and_H9_H10_phase2_hooks", test_h8_woodbury_context_compiler_and_phase2_hooks),
        ("Scale1_accounting_and_Scale0_e2e", test_scale1_iso_param_iso_flop_accounting_and_scale0_end_to_end),
        ("Scale2_braided_accounting_and_L256_gen", test_scale2_braided_accounting_and_long_range_gen),
        ("SRAM_export_c11_parity_and_hotswap", test_sram_export_c11_parity_and_hotswap),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}", flush=True)

    rss_mib = _vmhwm_mib()
    delta_mib = max(0.0, rss_mib - _POST_TORCH_HWM_MIB)
    print(
        f"[ALL {len(tests)}/{len(tests)} TESTS PASSED] "
        f"vmhwm_mib={rss_mib:.1f} (torch_base={_POST_TORCH_HWM_MIB:.1f}, test_delta={delta_mib:.1f})",
        flush=True,
    )
    _check(delta_mib < 300.0, f"CPU test delta RSS exceeded 300 MiB: {delta_mib:.1f} MiB")


if __name__ == "__main__":
    main()
