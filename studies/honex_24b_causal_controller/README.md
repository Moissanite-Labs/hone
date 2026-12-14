# 24-Byte Strictly-Causal Budget Controller (`HoneX24`)

A three-register (`24`-byte) fixed-point controller tracks an online escalation budget on non-stationary autoregressive token streams with zero floating-point arithmetic, zero heap allocation, and `O(1)` per-token cost, matching or beating an `8,192`-byte sliding-window quantile baseline across six shift regimes while cutting per-sequence controller state by `341×`.

During autoregressive rollouts in [`Moissanite-Labs/siliquant#184`](https://github.com/Moissanite-Labs/siliquant/pull/184), a static development-calibrated margin threshold (`tau = 3.125`) overshot its `10%` escalation budget to `35.2%` under on-trajectory distribution shift. Replacing the static threshold with a `W = 2048` sliding-window quantile buffer restored budget discipline, at the cost of `8,192` bytes of per-sequence history (`16,384` bytes once a sorted scratch buffer is maintained) and per-token quantile computation. Under heavy phase switching — the same workload regime that constrained precision-disaggregated serving in [`Moissanite-Labs/siliquant#183`](https://github.com/Moissanite-Labs/siliquant/pull/183) — a fixed-width ring buffer also suffers a structural lag-versus-variance trade-off: short windows (`W = 256`) collapse on heavy-tailed attention-sink bursts, while long windows (`W = 2048`) carry stale margins across abrupt domain transitions.

`HoneX24` replaces the sample ring with three signed 64-bit `Q32.32` registers (`sizeof(HoneX24State) == 24`, enforced at compile time via `_Static_assert`):

| Offset | Field | Domain (`Q32.32`, scale $S = 2^{32}$) | Role |
|---:|---|---|---|
| `0` | `tau_q32` | $[0,\, 256 S]$ | Strictly-causal Robbins–Monro quantile threshold |
| `8` | `debt_q32` | $[-d_{\max},\, +d_{\max}]$ (default $d_{\max} = 256 S$) | Signed cumulative budget debt $\sum (e_t - p^*)$ |
| `16` | `drift_q32` | $[-S,\, +S]$ | Slow EWMA of raw quantile residual ($\beta = 2^{-9}$) |

## Control Law & Anti-Windup Design

Every step depends only on the current margin $m_t$ (clamped to $[0, 256 S]$) and the $\mathcal{F}_{t-1}$-measurable state $(\tau_{t-1}, d_{t-1}, r_{t-1})$; there is no future or high-precision peeking:

1. **Asymmetric scale-proportional debt feedback:** Using `scale = max(tau, 0.25 S)`, compute $\mathrm{adj} = \lfloor (\lfloor \mathrm{scale}/2^{16} \rfloor \cdot \lfloor d/2^{16} \rfloor) / 2^{k_p} \rfloor$ with $k_p = 4$ when $d > 0$ (fast braking against budget overshoot) and $k_p = 9$ when $d \le 0$ (gentle release against undershoot), then set $\tau_{\mathrm{eff}} = \mathrm{clamp}(\tau - \mathrm{adj},\, 0,\, 256 S)$.
2. **Unconditional hard debt cap:** Emit $e_t = 0$ whenever $d_{t-1} \ge d_{\mathrm{hard}}$ (default $d_{\mathrm{hard}} = 16 S$), and otherwise $e_t = \mathbf{1}[m_t \le \tau_{\mathrm{eff}}]$.
3. **Decoupled anti-windup quantile update:** Compute $q_t = \mathbf{1}[m_t \le \tau_{t-1}]$ against the *raw* threshold $\tau_{t-1}$ rather than the capped bit $e_t$. Under a sustained collapse to zero margins, $e_t$ is repeatedly forced to `0` once $d \ge d_{\mathrm{hard}}$; coupling the threshold update to $e_t$ would wind $\tau$ *upward* while the stream sits at zero. Decoupling $q_t$ keeps $\tau$ descending strictly whenever $m_t \le \tau_{t-1}$ and $\tau_{t-1} > 0$.
4. **Regime-shift gear selection:** Select the shift exponent $\eta_{\mathrm{shift}} \in \{8, 6, 4, 2\}$ from $r_{t-1}$ against asymmetric thresholds $[(1 - p^*)/8,\, (1 - p^*)/16]$ (downward collapse) and $[-3 p^*/4,\, -p^*/2]$ (upward jump), then update $\tau_t = \mathrm{clamp}(\tau_{t-1} - \max(1, \lfloor \mathrm{scale} / 2^{16 + \eta_{\mathrm{shift}}} \rfloor) \cdot (2^{16} q_t - p^*_{Q16}),\, 0,\, 256 S)$.
5. **Debt & drift updates:** $d_t = \mathrm{clamp}(d_{t-1} + S e_t - p^*_S,\, -d_{\max},\, d_{\max})$ and $r_t = \mathrm{clamp}(r_{t-1} + \lfloor (S q_t - p^*_S - r_{t-1}) / 2^{\beta} \rfloor,\, -S,\, S)$.

Because ISO C11 leaves signed right shifts of negative integers implementation-defined, `src/honex_24b.h` defines `honex24_fshr64(x, k)` via unsigned bit-complement arithmetic (`~((uint64_t)x) >> k`) and proves its equivalence to mathematical $\lfloor x / 2^k \rfloor$ in Lean (`c11_neg_fshr_exact`) as well as testing it across a 162-point signed boundary grid.

## Formal Certificates (`lean/HoneX24CausalCert.lean`)

The standalone Pure-`Init` Lean `4.36.0` package (`zero` Mathlib, `zero` external dependencies, `-DwarningAsError=true`) verifies **40 theorems** (`7` with `[]` axioms, `33` with `[propext]` only; zero `Classical.choice`, zero `Quot.sound`, zero `sorry`/`axiom`/`admit`/`unsafe`/`native_decide`, `lake env leanchecker --fresh HoneX24CausalCert` exit code `0`):

- **24-byte packing soundness:** `state_bits_eq_192`, `state_bytes_eq_24`, `compression_ratio_w2048_exact` (`8192 = 341 * 24 + 8`), `pack192_lt_pow192`, `unpack192_pack192`, `pack192_injective`, `decodeI64_encodeI64`, and `state24_pack_unpack_roundtrip`.
- **Exact floor-shift & overflow absence:** `c11_neg_fshr_exact`, `fshr_abs_le`, `fshr_mono_right`, `step_no_overflow_all_intermediates` (every intermediate product and sum stays strictly inside signed 64-bit bounds $[-2^{63}, 2^{63}-1]$), `step_preserves_box`, and `trace_preserves_box` for arbitrary signed 64-bit input streams.
- **Unconditional adversarial budget bound:** `unconditional_adversarial_budget_bound` proves that for *any* valid configuration, *any* initial threshold $\tau_0$, and *any* finite stream of margins $m_1, \dots, m_T \in \mathbb{Z}$ (including all-zero or `INT64_MIN` adversaries),

$$S \cdot E_T \;\le\; p^*_S \cdot T + d_{\mathrm{hard}} + S - p^*_S.$$

  This bound is sharp: in `receipts/parity_golden.json`, `adversarial_all_zero_p10` (`2,000` zero margins) escalates `216` times against the ceiling $\lfloor (6553/65536)\cdot 2000 + 16 + (1 - 6553/65536) \rfloor = 216$, and `adversarial_all_zero_p05` escalates `116` times against its ceiling `116`.
- **Exact telescoping conservation on unsaturated windows:** `exact_telescoping_conservation` and `unsaturated_window_two_sided_bound` prove $d_T - d_0 = S E_T - p^*_S T$ and $|S E_T - p^*_S T| \le 2 d_{\max}$ whenever the lower clamp $-d_{\max}$ is not hit.
- **Anti-windup descent & lag obstruction:** `anti_windup_hard_cap_still_descends` proves $\tau$ still strictly decreases under $m_t \le \tau_{t-1}$ even when $d_{t-1} \ge d_{\mathrm{hard}}$ forces $e_t = 0$. Conversely, `step_jump_single_step_growth_obstruction` proves that single-step upward growth of $\tau$ is bounded by $\max(1, \lfloor \mathrm{scale}/2^{16 + \eta_{\min}} \rfloor) \cdot p^*_{Q16}$, establishing the exact mathematical origin of adaptation lag on abrupt upward scale jumps.

## Throughput & State Footprint (C11 `-O2`)

Measured via `honex_24b_o2 --bench 1000000` (median of 5 trials, `1,000,000` tokens for `HoneX24`, static threshold, and maintained sorted-array baselines; `100,000` tokens for quickselect `np.quantile` equivalent):

| Controller | State / Working Set | Median Latency | Throughput | Relative Speed |
|---|---:|---:|---:|---:|
| **`HoneX24` (ours)** | **`24 B`** | **`6.791 ns/tok`** | **`147.253 M tok/s`** | **`1.00×`** |
| `static_tau` (non-adaptive lower bound) | `8 B` | `0.400 ns/tok` | `2,499.756 M tok/s` | `0.06×` |
| `sliding_w256_sorted` (maintained sorted ring) | `1,024 B` ring / `2,048 B` total | `91.639 ns/tok` | `10.912 M tok/s` | `13.49×` slower |
| `sliding_w2048_sorted` (steelmanned sorted ring) | `8,192 B` ring / `16,384 B` total | `169.328 ns/tok` | `5.906 M tok/s` | `24.93×` slower |
| `sliding_w2048_quickselect` (`np.quantile` model) | `8,192 B` ring / `16,384 B` total | `6,824.874 ns/tok` | `0.147 M tok/s` | `1,004.99×` slower |

## Six-Regime Evaluation (`2,059,970` Token Steps per Controller)

`python/run_benchmark.py` evaluates five strictly-causal controllers across six regimes (`205,997` tokens/target/seed × 2 target rates × 5 seeds = `2,059,970` token evaluations per controller) and cross-checks bit-exact C11↔Python parity on all 12 seed-0 streams (`411,994` tokens). All numbers below are verified verbatim against `receipts/benchmark_receipt.json`.

> **Data provenance note:** `siliquant184_replay` is a summary-calibrated parametric reconstruction (`21,997` tokens, bimodal low-margin + drifting high-margin mixture reproducing the `~35.2%` static overshoot reported in `siliquant#184`); it does not embed private model activations or proprietary trace files.

### Target $p^* = 10\%$ (`6553/65536`, $\tau_0 = 3.125$) — 5-Seed Means

| Regime ($N$) | `StaticDev` Rate | `HoneX24` Rate (Err) | `W=2048` Rate (Err) | `HoneX24` Rec / Prec | `W=2048` Rec / Prec | $\Delta$Rec / $\Delta$Prec vs `W=2048` | `RandomNull` Prec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `siliquant184_replay` (`21,997`) | `35.03%` | **`10.00%` (`0.02 pp`)** | `9.95%` (`0.05 pp`) | **`50.31%` / `36.93%`** | `50.02%` / `36.89%` | **`+0.29` / `+0.05 pp`** | `7.32%` |
| `stationary_llm` (`20,000`) | `20.66%` | **`9.94%` (`0.07 pp`)** | `9.80%` (`0.20 pp`) | **`71.90%` / `30.02%`** | `70.92%` / `30.03%` | **`+0.99` / `-0.01 pp`** | `4.10%` |
| `bursty_phase_shift` (`24,000`) | `32.47%` | **`9.34%` (`0.66 pp`)** | `9.28%` (`0.72 pp`) | **`38.92%` / `35.54%`** | `36.69%` / `33.71%` | **`+2.23` / `+1.83 pp`** | `8.38%` |
| `attention_sink_heavy_tail` (`20,000`) | `31.52%` | **`9.65%` (`0.35 pp`)** | `9.59%` (`0.41 pp`) | `55.41%` / `34.27%` | `55.93%` / `34.81%` | `-0.52` / `-0.54 pp` | `6.06%` |
| `adversarial_oscillating` (`20,000`) | `47.61%` | **`9.98%` (`0.02 pp`)** | `9.86%` (`0.14 pp`) | **`33.67%` / `39.99%`** | `33.29%` / `40.05%` | **`+0.38` / `-0.06 pp`** | `11.78%` |
| `long_horizon_100k_drift` (`100,000`) | `39.92%` | **`9.94%` (`0.05 pp`)** | `9.93%` (`0.07 pp`) | `39.94%` / `35.96%` | `40.39%` / `36.41%` | `-0.45` / `-0.45 pp` | `8.95%` |

### Target $p^* = 5\%$ (`3276/65536`, $\tau_0 = 1.500$) — 5-Seed Means

| Regime ($N$) | `StaticDev` Rate | `HoneX24` Rate (Err) | `W=2048` Rate (Err) | `HoneX24` Rec / Prec | `W=2048` Rec / Prec | $\Delta$Rec / $\Delta$Prec vs `W=2048` | `W=256` Rec / Prec |
|---|---:|---:|---:|---:|---:|---:|---:|
| `siliquant184_replay` (`21,997`) | `22.76%` | **`5.01%` (`0.02 pp`)** | `4.96%` (`0.04 pp`) | **`27.94%` / `40.94%`** | `27.60%` / `40.84%` | **`+0.35` / `+0.10 pp`** | `27.53%` / `40.56%` |
| `stationary_llm` (`20,000`) | `11.75%` | **`4.97%` (`0.03 pp`)** | `4.92%` (`0.08 pp`) | **`42.13%` / `35.18%`** | `41.94%` / `35.40%` | `+0.19` / `-0.21 pp` | `41.29%` / `34.46%` |
| `bursty_phase_shift` (`24,000`) | `14.05%` | `4.50%` (`0.50 pp`) | **`4.61%` (`0.39 pp`)** | **`20.63%` / `39.04%`** | `20.34%` / `37.61%` | **`+0.29` / `+1.42 pp`** | `22.32%` / `38.20%` |
| `attention_sink_heavy_tail` (`20,000`) | `15.88%` | **`4.83%` (`0.17 pp`)** | `4.74%` (`0.26 pp`) | `32.04%` / `39.59%` | `32.41%` / `40.84%` | `-0.37` / `-1.25 pp` | `26.16%` / `31.70%` |
| `adversarial_oscillating` (`20,000`) | `36.27%` | **`4.97%` (`0.04 pp`)** | `4.93%` (`0.06 pp`) | **`17.41%` / `41.53%`** | `17.20%` / `41.34%` | **`+0.21` / `+0.19 pp`** | `16.12%` / `38.42%` |
| `long_horizon_100k_drift` (`100,000`) | `24.70%` | `4.99%` (`0.01 pp`) | `4.98%` (`0.01 pp`) | **`22.35%` / `40.12%`** | `22.20%` / `39.88%` | **`+0.14` / `+0.24 pp`** | `22.24%` / `39.88%` |

Across all `p* = 10%` regimes, `HoneX24` beats `SlidingW2048` on budget tracking error (`6/6`), stays within `-0.54 pp` of `W=2048` on recall and precision everywhere, and beats `W=2048` by `+2.23 pp` recall and `+1.83 pp` precision on `bursty_phase_shift`. By contrast, shortening the sliding window to `W = 256` (`1,024 B`) tracks `bursty_phase_shift` tightly (`0.13 pp` err) at the cost of severe heavy-tail degradation (`-11.37 pp` recall and `-7.85 pp` precision vs `W=2048` on `attention_sink_heavy_tail` at `p* = 10%`; `-6.25 pp` / `-9.14 pp` at `p* = 5%`).

## Honest Boundaries, Ablation & Scope Limits

1. **Adaptation lag on instantaneous step jumps:** Because `HoneX24` holds no sample buffer, `step_jump_single_step_growth_obstruction` limits how fast $\tau$ can move per token. On a synthetic `10×` scale step at $p^* = 10\%$, a `10×` downward collapse recovers within `25%` of the new quantile in `617` tokens, whereas a `10×` upward jump requires `3,638` tokens (`94` steps once the fast upward gear trips, preceded by drift EWMA integration). That asymmetry explains why `HoneX24` slightly undershoots budget during `bursty_phase_shift` (`0.66 pp` at `10%`, `0.50 pp` at `5%`): upward scale jumps briefly silence escalations until `drift_q32` crosses `-3 p*/4`.
2. **Bandwidth-lag Pareto frontier (`beta_shift` ablation):** Lowering `beta_shift` from `9` (default) to `5` cuts `bursty_phase_shift` budget error (`0.75 pp → 0.30 pp`) and lifts `bursty_phase_shift` recall (`+2.03 pp`), but costs `-6.11 pp` recall on `attention_sink_heavy_tail` (`56.40% → 50.30%`) and `-2.48 pp` on `adversarial_oscillating` (`34.62% → 32.14%`), because a fast drift filter mistakes temporary heavy-tail clusters for permanent regime shifts.
3. **Low-target heavy-tail precision nuance:** At $p^* = 5\%$ on `attention_sink_heavy_tail`, `HoneX24` trails `SlidingW2048` by `-1.25 pp` mean precision (`39.59%` vs `40.84%`, recall `-0.37 pp`), while remaining `+7.89 pp` ahead of `SlidingW256` (`31.70%`).
4. **Serving-plane boundary:** `HoneX24` eliminates per-sequence escalation-controller memory and quantile latency (`24 B`, `6.791 ns/tok`), which removes controller-side overhead across thousands of concurrent sequences. It does not by itself eliminate physical GPU weight-reload or KV-migration latency when disaggregated serving pools switch precision under `bursty_phase_shift` workloads (`siliquant#183`); those bottlenecks remain governed by serving-plane scheduling and checkpoint residency.

## Independent Verification & Reproduction

Run the entire verification suite from the repository root:

```bash
studies/honex_24b_causal_controller/check.sh
```

`check.sh` executes every gate in sequence with zero shared code between the C11 implementation and the pure-Python reference oracle:

1. Compiles `src/honex_24b_cli.c` with `gcc -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror -Wconversion -Wshadow` and with `-fsanitize=address,undefined -fno-sanitize-recover=all`.
2. Verifies **5-way byte-identical parity** (`C11 -O2`, `C11 ASan/UBSan`, `python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error`) against `receipts/parity_golden.json` (`SHA-256: 7d7588169051c57da36d601cebfa8e993f375a6cb9f8131003a62685ab99f5e9`, 8 suites covering `27,128` steps and the `162`-point `fshr64` grid), plus exact `fractions.Fraction` conservation checks and zero bare `assert` statements.
3. Re-runs `python/run_benchmark.py --verify receipts/benchmark_receipt.json` across all `2,059,970` token evaluations per controller and all 12 C11 stream-parity checks (`411,994` tokens).
4. Runs `python/test_mutations.py` and requires **`22/22` strict single-point mutants killed (`0` escaped)** across C11 compile/runtime, Python oracle, parity receipt tampering, and Lean escape scanning.
5. Verifies `sha256sum -c SHA256SUMS` and runs a live `1,000,000`-token C11 `--bench` smoke check.
6. Builds `lean/HoneX24CausalCert.lean` under Lean `4.36.0` (`-DwarningAsError=true`), checks `VerifyAxioms.lean` (`40/40` theorems with `axioms ⊆ {propext}`), and runs `lake env leanchecker --fresh HoneX24CausalCert` (`RC=0`).

## File Manifest

- `src/honex_24b.h` — Header-only ISO C11 24-byte controller (`_Static_assert(sizeof(HoneX24State) == 24)`).
- `src/honex_24b_cli.c` — C11 parity harness, binary stream verifier, and `1,000,000`-token latency benchmark.
- `python/honex_24b_oracle.py` — Zero-shared-code pure-Python (`int` / `fractions.Fraction`) reference oracle.
- `python/run_benchmark.py` — Reproducible 6-regime × 5-seed benchmark, C11 stream-parity cross-check, lag obstruction probe, and `beta_shift` ablation.
- `python/test_mutations.py` — 22-mutant strict verification suite (`22/22` killed).
- `lean/HoneX24CausalCert.lean` — Pure-`Init` Lean `4.36.0` formalization (40 theorems, `axioms ⊆ {propext}`).
- `lean/VerifyAxioms.lean` — Automated `#print axioms` audit for all 40 exported theorems.
- `receipts/parity_golden.json` — Canonical 5-way byte-identical parity receipt.
- `receipts/benchmark_receipt.json` — Canonical 6-regime benchmark & C11 stream-parity receipt.
- `check.sh` — End-to-end verification script executed in `.github/workflows/verify-honex-24b.yml`.
- `SHA256SUMS` — Integrity manifest for all study files.
