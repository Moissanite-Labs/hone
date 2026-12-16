"""Reproducible 6-regime benchmark & C11 stream cross-verification for HoneX24.

Evaluates the 24-byte HoneX24 controller against four strictly-causal baselines:
  1. StaticDev         (fixed dev-calibrated threshold, zero adaptation)
  2. SlidingW2048      (W=2048 ring buffer, 8,192 B float32 state, kp=1.5)
  3. SlidingW256       (W=256 ring buffer, 1,024 B float32 state, kp=1.5)
  4. RandomNull5Seed   (matched-rate Bernoulli escalation, 5 independent seeds)

Runs across 6 preregistered regimes (205,997 tokens per target rate x 2 target
rates = 411,994 tokens per seed) across 5 independent seeds (2,059,970 total
token evaluations), plus an adaptation-lag obstruction measurement and a
bandwidth-lag ablation (beta_shift=5 vs beta_shift=9).

Uses Python stdlib only and zero bare assert statements.
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
import json
import math
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from honex_24b_oracle import (  # noqa: E402
    HoneX24Config,
    HoneX24State,
    M_MAX_Q32,
    P05_Q16,
    P10_Q16,
    SCALE16,
    SCALE32,
    fnv1a_init,
    fnv1a_u64,
    honex24_step,
)

SEEDS = [0, 101, 202, 777, 2026]
REGIME_ORDER = [
    "siliquant184_replay",
    "stationary_llm",
    "bursty_phase_shift",
    "attention_sink_heavy_tail",
    "adversarial_oscillating",
    "long_horizon_100k_drift",
]


class BenchmarkError(RuntimeError):
    """Raised when benchmark verification or C11 stream parity fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise BenchmarkError(msg)


def float_to_q32(x: float) -> int:
    if x <= 0.0:
        return 0
    if x >= 256.0:
        return M_MAX_Q32
    return int(x * float(SCALE32))


class SlidingWindowCausalController:
    """Strictly-causal sliding-window quantile + proportional feedback controller.

    Maintains a sorted copy of the ring window via binary search so quantile
    queries match linear-interpolated np.quantile(window, q) exactly in stdlib.
    """

    def __init__(
        self,
        p_star: float,
        tau0: float,
        window_size: int = 2048,
        warmup_steps: int = 32,
        kp: float = 1.5,
        target_frac: float = 0.98,
    ) -> None:
        self.hard_cap = p_star
        self.target_rate = p_star * target_frac
        self.init_tau = tau0
        self.window_size = window_size
        self.warmup_steps = warmup_steps
        self.kp = kp
        self.ring: deque[float] = deque()
        self.sorted_vals: List[float] = []
        self.steps = 0
        self.escalated = 0

    def step(self, margin: float) -> int:
        n_win = len(self.sorted_vals)
        if n_win < self.warmup_steps:
            tau = self.init_tau
            warmup_cap = max(1, int(math.ceil(self.hard_cap * self.warmup_steps)))
            esc = 1 if (margin <= tau and self.escalated < warmup_cap) else 0
        else:
            r_so_far = self.escalated / max(self.steps, 1)
            q_eff = self.target_rate - self.kp * (r_so_far - self.target_rate)
            if q_eff < 0.0:
                q_eff = 0.0
            elif q_eff > 1.25 * self.target_rate:
                q_eff = 1.25 * self.target_rate

            if q_eff <= 0.0:
                esc = 0
            elif q_eff >= 1.0:
                esc = 1
            else:
                idx_f = q_eff * (n_win - 1)
                lo = int(math.floor(idx_f))
                hi = lo + 1 if (lo + 1) < n_win else (n_win - 1)
                frac = idx_f - lo
                tau = self.sorted_vals[lo] * (1.0 - frac) + self.sorted_vals[hi] * frac
                esc = 1 if margin <= tau else 0

            if esc == 1:
                max_allowed = int(math.floor(self.hard_cap * (self.steps + 1) + 1e-9))
                if (self.escalated + 1) > max_allowed:
                    esc = 0

        self.steps += 1
        self.escalated += esc

        if len(self.ring) == self.window_size:
            old_v = self.ring.popleft()
            del_idx = bisect.bisect_left(self.sorted_vals, old_v)
            del self.sorted_vals[del_idx]
        self.ring.append(margin)
        bisect.insort(self.sorted_vals, margin)
        return esc


def _gen_flip(rng: random.Random, m: float, beta: float = 1.35, base_noise: float = 0.002) -> int:
    # Monotone low-margin argmax-flip kernel calibrated to quantised decode telemetry.
    arg = beta * (m - 0.55)
    if arg > 60.0:
        p = base_noise
    elif arg < -60.0:
        p = base_noise + 0.65
    else:
        p = base_noise + (0.65 / (1.0 + math.exp(arg)))
    return 1 if rng.random() < p else 0


def generate_regimes(seed_offset: int) -> Dict[str, Tuple[List[float], List[int]]]:
    """Generate the 6 preregistered margin + argmax-flip streams for a given seed."""
    regimes: Dict[str, Tuple[List[float], List[int]]] = {}

    # 1. Receipt-calibrated replay of the live autoregressive trajectory shift
    #    (21,997 steps; dev tau=3.125 overshoots to ~35.1%, median ~8.3,
    #    on-trajectory 10th percentile shifts downward across the rollout).
    rng = random.Random(18401 + seed_offset)
    ms: List[float] = []
    fl: List[int] = []
    for t in range(21997):
        frac = t / 21997.0
        if rng.random() < 0.42:
            scale = 1.55 * (1.0 - 0.55 * frac) + 0.22
            m = rng.gammavariate(1.35, scale)
        else:
            m = max(0.05, rng.gauss(11.8 - 1.4 * frac, 2.5))
        ms.append(m)
        fl.append(_gen_flip(rng, m, beta=1.5, base_noise=0.0015))
    regimes["siliquant184_replay"] = (ms, fl)

    # 2. Stationary LLM decode (20,000 steps)
    rng = random.Random(20002 + seed_offset)
    ms, fl = [], []
    for _ in range(20000):
        if rng.random() < 0.25:
            m = rng.gammavariate(1.5, 1.4)
        else:
            m = max(0.05, rng.gauss(8.5, 2.2))
        ms.append(m)
        fl.append(_gen_flip(rng, m))
    regimes["stationary_llm"] = (ms, fl)

    # 3. Bursty phase shift: code -> formal -> prose -> hard formal -> code -> prose (24,000 steps)
    rng = random.Random(30003 + seed_offset)
    ms, fl = [], []
    phases = [
        (4000, 3.0, 9.0),
        (4000, 0.55, 3.5),
        (4000, 6.0, 16.0),
        (4000, 0.30, 2.2),
        (4000, 3.2, 10.0),
        (4000, 5.5, 15.0),
    ]
    for length, lo_scale, hi_mean in phases:
        for _ in range(length):
            if rng.random() < 0.30:
                m = rng.gammavariate(1.4, lo_scale)
            else:
                m = max(0.05, rng.gauss(hi_mean, hi_mean * 0.25))
            ms.append(m)
            fl.append(_gen_flip(rng, m, beta=1.2 / max(lo_scale, 0.35), base_noise=0.002))
    regimes["bursty_phase_shift"] = (ms, fl)

    # 4. Attention-sink heavy tail with >256 outliers and 500-token ambiguous bursts (20,000 steps)
    rng = random.Random(40004 + seed_offset)
    ms, fl = [], []
    for t in range(20000):
        u = rng.random()
        if u < 0.05:
            m = rng.uniform(80.0, 400.0)
        elif (t // 500) % 4 == 1 and u < 0.45:
            m = rng.gammavariate(1.2, 0.55)
        else:
            m = rng.gammavariate(2.0, 3.2)
        ms.append(m)
        fl.append(_gen_flip(rng, m))
    regimes["attention_sink_heavy_tail"] = (ms, fl)

    # 5. Adversarial multi-frequency oscillating margins (20,000 steps)
    rng = random.Random(50005 + seed_offset)
    ms, fl = [], []
    for t in range(20000):
        if t < 5000:
            hi = (t % 2 == 0)
        elif t < 10000:
            hi = ((t // 16) % 2 == 0)
        elif t < 15000:
            hi = ((t // 64) % 2 == 0)
        else:
            hi = ((t // 256) % 2 == 0)
        if hi:
            m = max(0.05, rng.gauss(12.0, 1.8))
        else:
            m = rng.gammavariate(1.3, 0.9)
        ms.append(m)
        fl.append(_gen_flip(rng, m))
    regimes["adversarial_oscillating"] = (ms, fl)

    # 6. Long-horizon 100,000-token non-stationary sinusoidal + linear drift
    rng = random.Random(60006 + seed_offset)
    ms, fl = [], []
    for t in range(100000):
        frac = t / 100000.0
        wave = 1.0 + 0.6 * math.sin(2.0 * math.pi * t / 12500.0)
        drift = (1.6 - 1.0 * frac) * wave
        if rng.random() < 0.30:
            m = rng.gammavariate(1.4, max(0.25, drift))
        else:
            m = max(0.05, rng.gauss(6.0 * max(0.3, drift), 1.8))
        ms.append(m)
        fl.append(_gen_flip(rng, m))
    regimes["long_horizon_100k_drift"] = (ms, fl)

    return regimes


def _score_decisions(escs: List[int], flips: List[int], p_star: float) -> Dict[str, float]:
    n = len(flips)
    n_esc = sum(escs)
    n_flip = sum(flips)
    tp = sum(1 for e, f in zip(escs, flips) if e == 1 and f == 1)
    rate = n_esc / n
    return {
        "rate_pct": round(100.0 * rate, 4),
        "err_pp": round(100.0 * abs(rate - p_star), 4),
        "recall_pct": round(100.0 * (tp / max(n_flip, 1)), 4),
        "precision_pct": round(100.0 * (tp / max(n_esc, 1)), 4),
        "n_esc": n_esc,
        "n_flip": n_flip,
        "tp": tp,
    }


def _eval_honex24(
    margins_q32: List[int],
    flips: List[int],
    p_star_q16: int,
    tau0_q32: int,
    beta_shift: int = 9,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    cfg = HoneX24Config(p_star_q16=p_star_q16, beta_shift=beta_shift)
    cfg.validate()
    st = HoneX24State.init(tau0_q32)
    escs: List[int] = []
    hard_cap_hits = 0
    trace_h = fnv1a_init()
    esc_h = fnv1a_init()

    for t, m_q32 in enumerate(margins_q32):
        if st.debt_q32 >= cfg.d_hard_q32:
            hard_cap_hits += 1
        e = honex24_step(st, cfg, m_q32)
        escs.append(e)
        esc_h = fnv1a_u64(esc_h, e)
        trace_h = fnv1a_u64(trace_h, t)
        trace_h = fnv1a_u64(trace_h, e)
        trace_h = fnv1a_u64(trace_h, st.tau_q32)
        trace_h = fnv1a_u64(trace_h, st.debt_q32)
        trace_h = fnv1a_u64(trace_h, st.drift_q32)

    p_star = p_star_q16 / float(SCALE16)
    metrics = _score_decisions(escs, flips, p_star)
    metrics["hard_cap_hits"] = hard_cap_hits
    receipt = {
        "n_steps": len(margins_q32),
        "esc_count": int(metrics["n_esc"]),
        "final_tau_q32": st.tau_q32,
        "final_debt_q32": st.debt_q32,
        "final_drift_q32": st.drift_q32,
        "trace_fnv64": f"{trace_h:016x}",
        "esc_fnv64": f"{esc_h:016x}",
    }
    return metrics, receipt


def _verify_c11_stream(
    c_bin: pathlib.Path,
    p_star_q16: int,
    tau0_q32: int,
    margins_q32: List[int],
    py_receipt: Dict[str, object],
    label: str,
) -> None:
    with tempfile.NamedTemporaryFile(prefix="honex24_stream_", suffix=".bin", delete=True) as tmp:
        chunk = struct.pack(f"<{len(margins_q32)}q", *margins_q32)
        tmp.write(chunk)
        tmp.flush()
        proc = subprocess.run(
            [str(c_bin), "--stream", str(p_star_q16), str(tau0_q32), tmp.name],
            check=False,
            capture_output=True,
            text=True,
        )
        _require(
            proc.returncode == 0,
            f"C11 --stream failed on {label} (rc={proc.returncode}): {proc.stderr}",
        )
        c_receipt = json.loads(proc.stdout)
        for key in (
            "n_steps",
            "esc_count",
            "final_tau_q32",
            "final_debt_q32",
            "final_drift_q32",
            "trace_fnv64",
            "esc_fnv64",
        ):
            _require(
                c_receipt[key] == py_receipt[key],
                f"C11/Python stream mismatch on {label}.{key}: C={c_receipt[key]} Py={py_receipt[key]}",
            )


def measure_step_jump_lag() -> Dict[str, object]:
    """Quantify minimum adaptation lag on instantaneous 10x margin step jumps."""
    cfg = HoneX24Config(p_star_q16=P10_Q16)
    cfg.validate()

    # Downward 10x step jump: stationary Exp(mean=10.0) -> Exp(mean=1.0) at t=4000
    # True 10th percentile drops from -10*ln(0.9)=1.0536 to -1*ln(0.9)=0.10536.
    rng = random.Random(9001)
    down_ms = [rng.expovariate(0.1) for _ in range(4000)] + [
        rng.expovariate(1.0) for _ in range(4000)
    ]
    target_down = -math.log(0.9)
    st = HoneX24State.init(float_to_q32(1.0536))
    lag_down_honex: Optional[int] = None
    for t, m in enumerate(down_ms):
        honex24_step(st, cfg, float_to_q32(m))
        if t >= 4000 and lag_down_honex is None:
            if (st.tau_q32 / float(SCALE32)) <= target_down * 1.25:
                lag_down_honex = t - 4000

    # Upward 10x step jump: Exp(mean=1.0) -> Exp(mean=10.0) at t=4000
    # True 10th percentile jumps from 0.10536 to 1.0536.
    rng = random.Random(9002)
    up_ms = [rng.expovariate(1.0) for _ in range(4000)] + [
        rng.expovariate(0.1) for _ in range(4000)
    ]
    target_up = -10.0 * math.log(0.9)
    st = HoneX24State.init(float_to_q32(0.10536))
    lag_up_honex: Optional[int] = None
    for t, m in enumerate(up_ms):
        honex24_step(st, cfg, float_to_q32(m))
        if t >= 4000 and lag_up_honex is None:
            if (st.tau_q32 / float(SCALE32)) >= target_up * 0.75:
                lag_up_honex = t - 4000

    # Exact theoretical upward growth floor: while drift hasn't tripped fast_up,
    # single-step growth <= eta_q16 * p_star_q16 <= (tau / 2^2) * p*.
    # To cross a 10x ratio (ln(10) = 2.3026) even at maximum gear eta_fast_up=2 (1/4),
    # each step multiplies tau by at most (1 + p*/4) = 1.025, requiring at least
    # ceil(ln(10) / ln(1 + p*/4)) = 94 steps strictly after drift trips!
    min_fast_gear_steps_10x = int(math.ceil(math.log(10.0) / math.log(1.0 + (P10_Q16 / float(SCALE16)) / 4.0)))

    return {
        "downward_10x_collapse_tokens_to_within_25pct": lag_down_honex,
        "upward_10x_jump_tokens_to_within_25pct": lag_up_honex,
        "theoretical_min_fast_gear_steps_10x_upward": min_fast_gear_steps_10x,
    }


def run_all_benchmarks(c_bin: Optional[pathlib.Path] = None) -> Dict[str, object]:
    targets = [
        ("p10", P10_Q16, 3.125),
        ("p05", P05_Q16, 1.500),
    ]

    per_target: Dict[str, object] = {}
    c11_stream_checks: List[Dict[str, object]] = []
    ablation_beta5_vs_beta9: Dict[str, object] = {}

    for t_label, p_q16, tau0 in targets:
        p_real = p_q16 / float(SCALE16)
        tau0_q32 = float_to_q32(tau0)

        # Accumulate per-regime across all 5 seeds
        agg: Dict[str, Dict[str, List[Dict[str, float]]]] = {
            r: {
                "HoneX24": [],
                "StaticDev": [],
                "SlidingW2048": [],
                "SlidingW256": [],
                "RandomNull5Seed": [],
            }
            for r in REGIME_ORDER
        }
        seed0_detail: Dict[str, object] = {}

        for seed in SEEDS:
            regimes = generate_regimes(seed)
            for rname in REGIME_ORDER:
                ms, fl = regimes[rname]
                ms_q32 = [float_to_q32(m) for m in ms]

                # 1. HoneX24 (24 B)
                m_hx, py_rcpt = _eval_honex24(ms_q32, fl, p_q16, tau0_q32, beta_shift=9)
                agg[rname]["HoneX24"].append(m_hx)

                if seed == 0 and c_bin is not None:
                    label = f"{t_label}/{rname}"
                    _verify_c11_stream(c_bin, p_q16, tau0_q32, ms_q32, py_rcpt, label)
                    c11_stream_checks.append(
                        {
                            "label": label,
                            "n_steps": py_rcpt["n_steps"],
                            "esc_count": py_rcpt["esc_count"],
                            "trace_fnv64": py_rcpt["trace_fnv64"],
                        }
                    )

                # Bandwidth-lag ablation on seed 0 at p*=10%
                if seed == 0 and t_label == "p10" and rname in (
                    "attention_sink_heavy_tail",
                    "adversarial_oscillating",
                    "bursty_phase_shift",
                ):
                    m_b5, _ = _eval_honex24(ms_q32, fl, p_q16, tau0_q32, beta_shift=5)
                    ablation_beta5_vs_beta9[rname] = {
                        "beta_shift_5_fast": {
                            "err_pp": m_b5["err_pp"],
                            "recall_pct": m_b5["recall_pct"],
                            "precision_pct": m_b5["precision_pct"],
                        },
                        "beta_shift_9_default": {
                            "err_pp": m_hx["err_pp"],
                            "recall_pct": m_hx["recall_pct"],
                            "precision_pct": m_hx["precision_pct"],
                        },
                        "recall_gain_pp": round(m_hx["recall_pct"] - m_b5["recall_pct"], 4),
                    }

                # 2. StaticDev (8 B, non-adaptive failure baseline)
                static_escs = [1 if m <= tau0 else 0 for m in ms]
                m_st = _score_decisions(static_escs, fl, p_real)
                agg[rname]["StaticDev"].append(m_st)

                # 3. SlidingW2048 (8,192 B ring)
                w2048 = SlidingWindowCausalController(p_real, tau0, window_size=2048)
                e2048 = [w2048.step(m) for m in ms]
                m_2048 = _score_decisions(e2048, fl, p_real)
                agg[rname]["SlidingW2048"].append(m_2048)

                # 4. SlidingW256 (1,024 B ring)
                w256 = SlidingWindowCausalController(p_real, tau0, window_size=256)
                e256 = [w256.step(m) for m in ms]
                m_256 = _score_decisions(e256, fl, p_real)
                agg[rname]["SlidingW256"].append(m_256)

                # 5. Matched Random-p* 5-seed null
                null_runs = []
                for ns in range(5):
                    nrng = random.Random(700000 + 1000 * seed + 37 * ns + len(rname))
                    nescs = [1 if nrng.random() < p_real else 0 for _ in ms]
                    null_runs.append(_score_decisions(nescs, fl, p_real))
                m_null = {
                    "rate_pct": round(sum(x["rate_pct"] for x in null_runs) / 5.0, 4),
                    "err_pp": round(sum(x["err_pp"] for x in null_runs) / 5.0, 4),
                    "recall_pct": round(sum(x["recall_pct"] for x in null_runs) / 5.0, 4),
                    "precision_pct": round(sum(x["precision_pct"] for x in null_runs) / 5.0, 4),
                }
                agg[rname]["RandomNull5Seed"].append(m_null)

                if seed == 0:
                    seed0_detail[rname] = {
                        "n_steps": len(ms),
                        "HoneX24": m_hx,
                        "StaticDev": m_st,
                        "SlidingW2048": m_2048,
                        "SlidingW256": m_256,
                        "RandomNull5Seed": m_null,
                        "delta_vs_w2048": {
                            "err_pp": round(m_hx["err_pp"] - m_2048["err_pp"], 4),
                            "recall_pp": round(m_hx["recall_pct"] - m_2048["recall_pct"], 4),
                            "precision_pp": round(m_hx["precision_pct"] - m_2048["precision_pct"], 4),
                        },
                    }

        five_seed_summary: Dict[str, object] = {}
        for rname in REGIME_ORDER:
            row: Dict[str, object] = {}
            for ctrl in ("HoneX24", "StaticDev", "SlidingW2048", "SlidingW256", "RandomNull5Seed"):
                xs = agg[rname][ctrl]
                row[ctrl] = {
                    "mean_rate_pct": round(sum(x["rate_pct"] for x in xs) / len(xs), 4),
                    "mean_err_pp": round(sum(x["err_pp"] for x in xs) / len(xs), 4),
                    "max_err_pp": round(max(x["err_pp"] for x in xs), 4),
                    "mean_recall_pct": round(sum(x["recall_pct"] for x in xs) / len(xs), 4),
                    "mean_precision_pct": round(sum(x["precision_pct"] for x in xs) / len(xs), 4),
                }
            d_recs = [
                h["recall_pct"] - w["recall_pct"]
                for h, w in zip(agg[rname]["HoneX24"], agg[rname]["SlidingW2048"])
            ]
            d_precs = [
                h["precision_pct"] - w["precision_pct"]
                for h, w in zip(agg[rname]["HoneX24"], agg[rname]["SlidingW2048"])
            ]
            row["honex24_minus_w2048"] = {
                "mean_recall_pp": round(sum(d_recs) / len(d_recs), 4),
                "min_recall_pp": round(min(d_recs), 4),
                "mean_precision_pp": round(sum(d_precs) / len(d_precs), 4),
                "min_precision_pp": round(min(d_precs), 4),
            }
            five_seed_summary[rname] = row

        per_target[t_label] = {
            "p_star_q16": p_q16,
            "p_star_exact": f"{p_q16}/{SCALE16}",
            "tau0": tau0,
            "seed0": seed0_detail,
            "five_seed_summary": five_seed_summary,
        }

    return {
        "schema_version": "honex24-benchmark-v1",
        "seeds": SEEDS,
        "steps_per_target_per_seed": 205997,
        "total_token_evaluations_per_controller": 205997 * 2 * len(SEEDS),
        "state_bytes": {
            "HoneX24": 24,
            "SlidingW2048_ring": 8192,
            "SlidingW2048_ratio_floor": 8192 // 24,
            "SlidingW256_ring": 1024,
        },
        "targets": per_target,
        "ablation_beta5_vs_beta9_p10_seed0": ablation_beta5_vs_beta9,
        "step_jump_lag_obstruction": measure_step_jump_lag(),
        "c11_stream_parity_checks": c11_stream_checks,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run 6-regime HoneX24 benchmark suite.")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Write JSON receipt to path.")
    parser.add_argument("--verify", type=pathlib.Path, default=None, help="Verify exact match against saved receipt.")
    parser.add_argument("--c-bin", type=pathlib.Path, default=None, help="Optional C11 binary for 411,994-step stream parity.")
    args = parser.parse_args(argv)

    result = run_all_benchmarks(c_bin=args.c_bin)
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    if args.verify is not None:
        saved = json.loads(args.verify.read_text(encoding="utf-8"))
        # If --c-bin was omitted during verify, compare everything except optional c11_stream_parity_checks
        cmp_new = dict(result)
        cmp_old = dict(saved)
        if args.c_bin is None:
            cmp_new.pop("c11_stream_parity_checks", None)
            cmp_old.pop("c11_stream_parity_checks", None)
        if json.dumps(cmp_new, sort_keys=True) != json.dumps(cmp_old, sort_keys=True):
            sys.stderr.write(f"ERROR: benchmark receipt mismatch against {args.verify}\n")
            return 1
        print(f"PASS: benchmark receipt verified deterministically against {args.verify}")
        return 0

    if args.out is None:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
