"""Independent pure-Python exact integer / Fraction reference oracle for HoneX24.

Zero code is shared with the C11 implementation (src/honex_24b.h). Every
intermediate integer value is explicitly checked against signed 64-bit bounds
[-2^63, 2^63 - 1], and budget conservation is cross-checked in exact rational
arithmetic (fractions.Fraction). Zero bare assert statements are used.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import pathlib
import sys
from typing import Iterable, List, Tuple

INT64_MIN = -(1 << 63)
INT64_MAX = (1 << 63) - 1
MASK64 = (1 << 64) - 1

SCALE32 = 1 << 32
SCALE16 = 1 << 16
M_MAX_Q32 = 256 << 32
TAU_FLOOR_Q32 = 1 << 30
DRIFT_MAX_Q32 = SCALE32

P10_Q16 = 6553
P05_Q16 = 3276


class OracleInvariantError(RuntimeError):
    """Raised when any 64-bit range, state-box, or rational budget invariant fails."""


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise OracleInvariantError(msg)


def _check_i64(val: int, label: str) -> int:
    _require(INT64_MIN <= val <= INT64_MAX, f"int64 overflow in {label}: {val}")
    return val


def fshr64(x: int, k: int) -> int:
    """Exact mathematical floor(x / 2^k) on signed 64-bit integers."""
    _check_i64(x, "fshr64.x")
    _require(0 <= k <= 62, f"invalid shift k={k}")
    # Independent definition via exact Python floor division by 2**k
    q = x // (1 << k)
    return _check_i64(q, "fshr64.out")


def clamp64(x: int, lo: int, hi: int) -> int:
    _check_i64(x, "clamp64.x")
    _require(lo <= hi, f"invalid clamp bounds [{lo}, {hi}]")
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@dataclass(frozen=True)
class HoneX24Config:
    p_star_q16: int
    kp_pos_shift: int = 4
    kp_neg_shift: int = 9
    beta_shift: int = 9
    eta_slow: int = 8
    eta_med: int = 6
    eta_fast_down: int = 4
    eta_fast_up: int = 2
    d_hard_q32: int = 16 * SCALE32
    d_max_q32: int = 256 * SCALE32

    def validate(self) -> None:
        _require(1 <= self.p_star_q16 <= 65535, "p_star_q16 out of [1, 65535]")
        for name in (
            "kp_pos_shift",
            "kp_neg_shift",
            "beta_shift",
            "eta_slow",
            "eta_med",
            "eta_fast_down",
            "eta_fast_up",
        ):
            v = getattr(self, name)
            _require(0 <= v <= 20, f"{name} out of [0, 20]: {v}")
        _require(0 <= self.d_hard_q32, "d_hard_q32 must be >= 0")
        _require(self.d_max_q32 <= M_MAX_Q32, "d_max_q32 exceeds M_MAX_Q32")
        _require(
            self.d_max_q32 >= self.d_hard_q32 + SCALE32,
            "d_max_q32 must be >= d_hard_q32 + SCALE32",
        )


@dataclass
class HoneX24State:
    tau_q32: int
    debt_q32: int = 0
    drift_q32: int = 0

    @classmethod
    def init(cls, tau0_q32: int) -> "HoneX24State":
        return cls(
            tau_q32=clamp64(tau0_q32, 0, M_MAX_Q32),
            debt_q32=0,
            drift_q32=0,
        )

    def check_box(self, cfg: HoneX24Config) -> None:
        _require(0 <= self.tau_q32 <= M_MAX_Q32, f"tau out of box: {self.tau_q32}")
        _require(
            -cfg.d_max_q32 <= self.debt_q32 <= cfg.d_max_q32,
            f"debt out of box: {self.debt_q32}",
        )
        _require(
            -DRIFT_MAX_Q32 <= self.drift_q32 <= DRIFT_MAX_Q32,
            f"drift out of box: {self.drift_q32}",
        )


def honex24_step(
    st: HoneX24State,
    cfg: HoneX24Config,
    margin_q32: int,
) -> int:
    """Execute one strictly-causal step with explicit int64 overflow checking."""
    st.check_box(cfg)
    m = clamp64(margin_q32, 0, M_MAX_Q32)
    p_star_q32 = _check_i64(cfg.p_star_q16 << 16, "p_star_q32")

    # 1. Scale-proportional asymmetric debt feedback
    scale = st.tau_q32 if st.tau_q32 > TAU_FLOOR_Q32 else TAU_FLOOR_Q32
    scale_q16 = fshr64(scale, 16)
    debt_q16 = fshr64(st.debt_q32, 16)
    kp_s = cfg.kp_pos_shift if st.debt_q32 > 0 else cfg.kp_neg_shift
    prod = _check_i64(scale_q16 * debt_q16, "scale_q16*debt_q16")
    adj_q32 = fshr64(prod, kp_s)
    tau_eff = clamp64(_check_i64(st.tau_q32 - adj_q32, "tau-adj"), 0, M_MAX_Q32)

    # 2. Strictly-causal decision with unconditional hard debt cap
    if st.debt_q32 >= cfg.d_hard_q32:
        esc = 0
    else:
        esc = 1 if m <= tau_eff else 0

    # 3. Anti-windup raw quantile indicator against tau_t
    q_ind = 1 if m <= st.tau_q32 else 0

    # 4. F_{t-1}-measurable adaptive gear from persistent drift_q32
    one_minus_p = _check_i64(SCALE32 - p_star_q32, "one_minus_p")
    hi_fast = fshr64(one_minus_p, 3)
    hi_med = fshr64(one_minus_p, 4)
    lo_fast = _check_i64(-fshr64(_check_i64(p_star_q32 * 3, "3*p_star"), 2), "lo_fast")
    lo_med = _check_i64(-fshr64(p_star_q32, 1), "lo_med")

    if st.drift_q32 >= hi_fast:
        eta_shift = cfg.eta_fast_down
    elif st.drift_q32 <= lo_fast:
        eta_shift = cfg.eta_fast_up
    elif st.drift_q32 >= hi_med or st.drift_q32 <= lo_med:
        eta_shift = cfg.eta_med
    else:
        eta_shift = cfg.eta_slow

    # 5. Robbins-Monro quantile update
    err_q16 = _check_i64((SCALE16 if q_ind else 0) - cfg.p_star_q16, "err_q16")
    eta_q16 = fshr64(scale, 16 + eta_shift)
    if eta_q16 < 1:
        eta_q16 = 1
    delta_tau = _check_i64(eta_q16 * err_q16, "delta_tau")
    next_tau = clamp64(_check_i64(st.tau_q32 - delta_tau, "tau-delta"), 0, M_MAX_Q32)

    # 6. Budget debt update
    esc_q32 = SCALE32 if esc else 0
    debt_delta = _check_i64(esc_q32 - p_star_q32, "debt_delta")
    next_debt = clamp64(
        _check_i64(st.debt_q32 + debt_delta, "debt+delta"),
        -cfg.d_max_q32,
        cfg.d_max_q32,
    )

    # 7. Regime-shift drift EWMA update
    q_err_q32 = _check_i64((SCALE32 if q_ind else 0) - p_star_q32, "q_err_q32")
    drift_diff = _check_i64(q_err_q32 - st.drift_q32, "q_err-drift")
    drift_step = fshr64(drift_diff, cfg.beta_shift)
    next_drift = clamp64(
        _check_i64(st.drift_q32 + drift_step, "drift+step"),
        -DRIFT_MAX_Q32,
        DRIFT_MAX_Q32,
    )

    st.tau_q32 = next_tau
    st.debt_q32 = next_debt
    st.drift_q32 = next_drift
    st.check_box(cfg)
    return esc


# ---------- Exact FNV-1a & SplitMix64 (Bit-Identical to C11) ----------

def fnv1a_init() -> int:
    return 0xCBF29CE484222325


def fnv1a_u64(h: int, val: int) -> int:
    u = val & MASK64
    for i in range(8):
        h ^= (u >> (8 * i)) & 0xFF
        h = (h * 0x100000001B3) & MASK64
    return h


def splitmix64_stream(seed: int, n_steps: int) -> List[int]:
    state = seed & MASK64
    out: List[int] = []
    for t in range(n_steps):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        r = (z ^ (z >> 31)) & MASK64
        phase = t // 2000
        if phase == 0:
            m = r & ((1 << 36) - 1)
        elif phase == 1:
            m = r & ((1 << 33) - 1)
        elif phase == 2:
            if (r & 0x1F) == 0:
                m = (r >> 8) & ((1 << 31) - 1)
            else:
                m = (8 << 32) + ((r >> 8) & ((1 << 37) - 1))
        elif phase == 3:
            if ((t >> 7) & 1) == 0:
                m = r & ((1 << 30) - 1)
            else:
                m = (128 << 32) + (r & ((1 << 35) - 1))
        else:
            tag = r & 0x3F
            if tag == 0:
                m = INT64_MIN
            elif tag == 1:
                m = INT64_MAX
            else:
                m = (r >> 6) & ((1 << 35) - 1)
        out.append(m)
    return out


def run_parity_case(
    name: str,
    p_star_q16: int,
    tau0_q32: int,
    margins: Iterable[int],
    cfg: HoneX24Config | None = None,
) -> dict:
    if cfg is None:
        cfg = HoneX24Config(p_star_q16=p_star_q16)
    cfg.validate()
    st = HoneX24State.init(tau0_q32)
    st.check_box(cfg)

    p_rat = Fraction(p_star_q16, SCALE16)
    d_hard_rat = Fraction(cfg.d_hard_q32, SCALE32)
    d_max_rat = Fraction(cfg.d_max_q32, SCALE32)

    esc_count = 0
    hard_cap_hits = 0
    lower_clamp_hit = False
    min_debt = st.debt_q32
    max_debt = st.debt_q32
    h = fnv1a_init()
    n_steps = 0

    for t, m in enumerate(margins):
        if st.debt_q32 >= cfg.d_hard_q32:
            hard_cap_hits += 1
        prev_debt = st.debt_q32
        esc = honex24_step(st, cfg, m)
        unclamped_debt = prev_debt + ((SCALE32 if esc else 0) - (p_star_q16 << 16))
        if unclamped_debt < -cfg.d_max_q32:
            lower_clamp_hit = True
        # Upper clamp must NEVER trigger from debt_0 <= d_hard + S - p*
        _require(
            unclamped_debt <= cfg.d_hard_q32 + SCALE32 - (p_star_q16 << 16),
            f"upper debt bound violated in {name} at step {t}: {unclamped_debt}",
        )
        esc_count += esc
        if st.debt_q32 < min_debt:
            min_debt = st.debt_q32
        if st.debt_q32 > max_debt:
            max_debt = st.debt_q32
        h = fnv1a_u64(h, t)
        h = fnv1a_u64(h, esc)
        h = fnv1a_u64(h, st.tau_q32)
        h = fnv1a_u64(h, st.debt_q32)
        h = fnv1a_u64(h, st.drift_q32)
        n_steps += 1

    # Exact Fraction verification of unconditional upper budget theorem:
    # E_T <= p* * T + d_hard + (1 - p*)
    upper_bound_rat = p_rat * n_steps + d_hard_rat + (1 - p_rat)
    _require(
        Fraction(esc_count, 1) <= upper_bound_rat,
        f"unconditional upper budget bound failed in {name}: {esc_count} > {upper_bound_rat}",
    )

    # Exact Fraction verification of telescoping conservation when unsaturated
    if not lower_clamp_hit:
        exact_debt_rat = Fraction(esc_count, 1) - p_rat * n_steps
        _require(
            Fraction(st.debt_q32, SCALE32) == exact_debt_rat,
            f"telescoping conservation mismatch in {name}",
        )
        _require(
            abs(exact_debt_rat) <= d_max_rat,
            f"unsaturated debt exceeded d_max in {name}",
        )

    return {
        "esc_count": esc_count,
        "final_debt_q32": st.debt_q32,
        "final_drift_q32": st.drift_q32,
        "final_tau_q32": st.tau_q32,
        "hard_cap_hits": hard_cap_hits,
        "max_debt_q32": max_debt,
        "min_debt_q32": min_debt,
        "n_steps": n_steps,
        "name": name,
        "p_star_q16": p_star_q16,
        "tau0_q32": tau0_q32,
        "trace_fnv64": f"{h:016x}",
    }


def build_parity_payload() -> dict:
    fshr_xs = [
        INT64_MIN,
        INT64_MIN + 1,
        -M_MAX_Q32,
        -SCALE32 - 1,
        -SCALE32,
        -65537,
        -65536,
        -3,
        -2,
        -1,
        0,
        1,
        65535,
        65536,
        SCALE32,
        M_MAX_Q32,
        INT64_MAX - 1,
        INT64_MAX,
    ]
    fshr_ks = [0, 1, 2, 4, 9, 16, 20, 32, 62]
    fshr_hash = fnv1a_init()
    for x in fshr_xs:
        for k in fshr_ks:
            q = fshr64(x, k)
            # Independent two's-complement cross-check for negative x
            if k > 0 and x < 0:
                inv = (~(x & MASK64)) & MASK64
                q_twos = -(inv >> k) - 1
                _require(q == q_twos, f"two's-complement mismatch for x={x}, k={k}")
            fshr_hash = fnv1a_u64(fshr_hash, x)
            fshr_hash = fnv1a_u64(fshr_hash, k)
            fshr_hash = fnv1a_u64(fshr_hash, q)

    tau_dev10 = (3 << 32) + (1 << 29)  # 3.125
    tau_dev05 = (1 << 32) + (1 << 31)  # 1.500

    boundary_pat = [
        INT64_MIN,
        INT64_MIN + 1,
        -1,
        0,
        1,
        M_MAX_Q32 - 1,
        M_MAX_Q32,
        M_MAX_Q32 + 1,
        INT64_MAX - 1,
        INT64_MAX,
    ]
    buf_bound = [boundary_pat[i % 10] for i in range(1000)]
    buf_zero = [0] * 2000
    buf_max = [M_MAX_Q32] * 2000
    buf_multi10 = splitmix64_stream(0x2026121400000001, 10000)
    buf_multi05 = splitmix64_stream(0x2026121400000002, 10000)

    upper_clamp_pat = [INT64_MAX, M_MAX_Q32 + 1, M_MAX_Q32, INT64_MIN]
    buf_upper_clamp = [upper_clamp_pat[i % 4] for i in range(64)]
    buf_eta_floor = [0 if (i & 1) == 0 else SCALE32 for i in range(64)]
    cfg_eta_floor = HoneX24Config(
        p_star_q16=P10_Q16,
        eta_slow=16,
        eta_med=16,
        eta_fast_down=16,
        eta_fast_up=16,
    )

    cases = [
        run_parity_case("extreme_int64_boundaries_p10", P10_Q16, tau_dev10, buf_bound),
        run_parity_case("adversarial_all_zero_p10", P10_Q16, tau_dev10, buf_zero),
        run_parity_case("adversarial_all_max_p10", P10_Q16, tau_dev10, buf_max),
        run_parity_case("adversarial_all_zero_p05", P05_Q16, tau_dev05, buf_zero),
        run_parity_case("multiphase_splitmix64_p10", P10_Q16, tau_dev10, buf_multi10),
        run_parity_case("multiphase_splitmix64_p05", P05_Q16, tau_dev05, buf_multi05),
        run_parity_case("upper_margin_clamp_at_mmax_p10", P10_Q16, M_MAX_Q32, buf_upper_clamp),
        run_parity_case("eta_floor_shift16_p10", P10_Q16, 0, buf_eta_floor, cfg=cfg_eta_floor),
    ]

    return {
        "abi": {
            "sizeof_state_bytes": 24,
            "offset_tau_q32": 0,
            "offset_debt_q32": 8,
            "offset_drift_q32": 16,
        },
        "cases": cases,
        "fshr64_grid_count": len(fshr_xs) * len(fshr_ks),
        "fshr64_grid_fnv64": f"{fshr_hash:016x}",
        "schema_version": "honex24-parity-v1",
    }


def render_canonical_json(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure-Python reference oracle for HoneX24.")
    parser.add_argument("--out", type=pathlib.Path, default=None, help="Write canonical JSON output to path.")
    parser.add_argument("--compare", type=pathlib.Path, default=None, help="Assert byte-identical match to file.")
    args = parser.parse_args(argv)

    payload = build_parity_payload()
    rendered = render_canonical_json(payload)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")

    if args.compare is not None:
        expected = args.compare.read_text(encoding="utf-8")
        if rendered != expected:
            sys.stderr.write(f"ERROR: byte mismatch against {args.compare}\n")
            return 1
        print(f"PASS: byte-identical parity verified against {args.compare}")
        return 0

    if args.out is None:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
