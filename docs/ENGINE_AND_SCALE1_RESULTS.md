# Hone Engine Prototype and Single-Seed Scale-1 Pilot Results

Standard Transformers pay twice for the same design choice: they store radial weight gauge alongside direction, and they push every token through the same dense stack where stored facts and iterative computation share the same matrices. Hone separates those roles into modular operators — canonical spherical weight geometry (`H2`), decoupled product-key associative memory (`H1`), adaptive-depth continuous latent refinement (`H3`, `H4`), surprise-weighted minimum-description-length training (`H5`), Wishart-aware gauge-fixed low-bit quantisation paired with a C11 LUT engine (`H6`), and Wishart-pullback orthogonal micro-plasticity (`H7`) — together with five Layer-2 structural unlocks: closed-form Woodbury fast-weight context compilation (`H8`), exact $O(P \log P)$ Cayley-Butterfly orthogonal operators (`H11`), delta-sparse residual propagation (`H12`), alternating proximal constraint projection (`H13`), and $O(1)$-memory implicit-adjoint differentiation paired with compact verified skill patches (`H14a`, `H14b`), plus Phase-2 exact-interface hooks for multigrid hierarchies (`H9`) and projective data-gauge quotients (`H10`).

Every mechanism in `hone/` ships with a matched null at equal parameter count (or matched active FLOPs) so measurements can falsify what fails rather than hiding trade-offs behind an aggregate score. The measurements below are from a **single-seed (`seed=42`), short-horizon (`19.66M`-token) pilot of the Scale-1 harness** (`~19.7M` parameters on Suite A, `~17.8M` on Suite B; four NVIDIA H200 jobs totalling `9,668 s` / `$13.43` on Hugging Face Jobs; curated summary in [`benchmarks/results_scale1_dec10.json`](../benchmarks/results_scale1_dec10.json)). They are **not** full pre-registered Scale-1 (`S >= 5` seeds, `~1B–3B` tokens) and are scored strictly against [`docs/PREREGISTRATION.md`](PREREGISTRATION.md) §3 below.

## Pre-registration deviations and pilot provenance

Recording deviations explicitly alongside the pilot numbers keeps the boundary between exploratory debugging and confirmatory testing clear:

1. **Pilot horizon and seed count:** This run used a single seed (`seed=42`) and `19.66M` training tokens on WikiText-103 rather than the `S >= 5` seeds and `~1B–3B` tokens registered for full Scale-1, so no hypothesis can be promoted from this pilot alone.
2. **Pre-registration timeline:** Job 1 (`cfe34949`, authored `2026-12-10 20:12:01 -0600`) ran from code committed roughly 43 seconds before the base pre-registration seal (`6de7e6f`, `20:12:44 -0600`), with the harness and arm definitions written alongside the seal.
3. **Optimiser schedule change between Job 1 and Job 2:** After Job 1 showed uniform AdamW weight decay eroding rarely accessed product-key memory slots by `+0.64` to `+1.48` PPL, Job 2 split `core.memory.{values,k1,k2}` into a `weight_decay=0.0, lr=3x` group. That is a deviation from the identical-LR-schedule clause of §3; both Job 1 and Job 2 Suite-A tables are preserved in [`benchmarks/results_scale1_dec10.json`](../benchmarks/results_scale1_dec10.json).
4. **H5 weight clamping and renormalisation:** `hone/objective.py` clamps raw weights `1 + alpha * (p_err - p_bar)` at `0.1` and renormalises per sequence to mean `1.0`, rather than leaving §2 P5's `1 + p - p_bar` unclamped.
5. **Curvature-EMA train-mode causality bug during the Dec-10 run:** During the Dec-10 pilot, `GaugeQuantLinear.forward` updated `act_sq_ema` before `F.linear`, causing a slight batch/future-token dependence in `Hone-Full-Ternary` during training (not in eval). That bug is now fixed in `hone/quant_sram.py` and `hone/model.py` by quantising before recording statistics and deferring EMA flushing across iterative refinement steps, with strict `0.0` train- and eval-mode causality tests in `tests/test_hone_cpu.py`.
6. **JSON provenance:** `benchmarks/results_scale1_dec10.json` is a curated summary transcribed from Hugging Face Jobs stdout logs under a private account namespace rather than raw committed per-job `HONE_RESULT_JSON` dumps. Going forward, raw per-job JSON receipts will be committed directly.

## Package layout

| Component | Module | Hypothesis / Null |
|---|---|---|
| Canonical spherical weight & activation geometry, `0-bpw` RoPE key bias | [`hone/gauge.py`](../hone/gauge.py) | `H2` vs un-gauged Euclidean linear/RMSNorm |
| Product-key associative memory & causal Woodbury context compiler | [`hone/memory.py`](../hone/memory.py) | `H1` vs iso-param dense FFN; `H8` vs quadratic KV control |
| Exact $O(P \log P)$ Cayley-Butterfly orthogonal operator | [`hone/butterfly.py`](../hone/butterfly.py) | `H11` vs dense $O(d^2)$ linear layers |
| Adaptive-depth latent loop, delta-sparsity, proximal projection, JFB adjoint | [`hone/refine.py`](../hone/refine.py) | `H3`/`H4` vs fixed-depth null; `H12` vs random coordinate-masking null; `H13`, `H14a` |
| Gauge-fixed ternary / Q2 / Q4 STE with Wishart $H_a = H + aI$ + JIT C11 LUT | [`hone/quant_sram.py`](../hone/quant_sram.py), [`hone/csrc/hone_sram_lut.c`](../hone/csrc/hone_sram_lut.c) | `H6` vs un-gauged Euclidean ternary null and FP32/BLAS/BF16/INT8 CPU baselines |
| Wishart-pullback orthogonal adapters & integrity-checked kilobyte skill patches | [`hone/plasticity.py`](../hone/plasticity.py) | `H7`, `H14b` vs matched-spectrum random-orth, random LoRA, and $a=0$ zero-projector control |
| Surprise / failure-boundary MDL loss | [`hone/objective.py`](../hone/objective.py) | `H5` vs uniform cross-entropy null |
| Exact-adjoint multigrid & projective data-gauge interfaces | [`hone/phase2_hooks.py`](../hone/phase2_hooks.py) | `H9`, `H10` Phase-2 exact unit-verified hooks |
| Controlled ablation runner & CPU SRAM harness | [`benchmarks/train_ablation.py`](../benchmarks/train_ablation.py), [`benchmarks/bench_c11_cpu.py`](../benchmarks/bench_c11_cpu.py) | Scale-0 local CPU (`d=64`) and Scale-1 cloud GPU (`~19.7M`) |

## Suite A — WikiText-103 language modelling (`19.7M` params, `19.66M` tokens, `seed=42`)

All arms trained for `1,200` steps (`batch_size=64`, `seq_len=256`, train-only BPE-4096 over `Salesforce/wikitext` `wikitext-103-raw-v1`, single seed `42`, with the Job-2 `core.memory.*` `weight_decay=0.0, lr=3x` schedule noted above).

**Expected depth vs executed FLOPs:** Standard evaluation ran with `early_exit_eval=False`, so every `adaptive_depth=True` arm executed all `k_max = 6` dense refinement steps (`75.8M` non-embedding FLOPs/tok for the standard Hone core, `1.97x` `Baseline-Transformer` and `2.00x` `Null-H3H4-FixedDepth`) even when its ACT expected halt depth was `~3.0–3.2`. Both executed FLOPs (`K_exec`) and theoretical expected-depth FLOPs (`K_exp`) are listed separately below.

| Arm | Total Params | Executed FLOPs/tok (`K_exec`) | Expected-Depth FLOPs/tok (`K_exp`) | Val PPL | Peak VRAM | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline-Transformer` (RMSNorm + RoPE + SwiGLU + GQA) | `19,798,528` | `38.5M` (`6.0`) | `38.5M` (`6.00`) | **`32.420`** | `4,096 MiB` | `27.3s` |
| `Null-H1-DenseFFN` (iso-param dense FFN, `2.88x` Hone / `5.65x` Base exec FLOPs) | `19,746,746` | `217.9M` (`6.0`) | `112.2M` (`3.09`) | `32.610` | `13,527 MiB` | `109.1s` |
| `Unlock-H13-ProximalProj` (`typed_sphere` inside loop) | `19,725,723` | `75.8M` (`6.0`) | `40.2M` (`3.19`) | `36.987` | `9,237 MiB` | `117.7s` |
| `Null-H2-NoGauge` (un-gauged Euclidean BF16) | `19,719,707` | `75.8M` (`6.0`) | `38.6M` (`3.06`) | `37.431` | `9,989 MiB` | `89.1s` |
| `Null-H3H4-FixedDepth` (uniform $K=3$) | `19,725,723` | `37.9M` (`3.0`) | `37.9M` (`3.00`) | `37.541` | `5,085 MiB` | `55.1s` |
| `Null-H5-UniformCE` | `19,725,723` | `75.8M` (`6.0`) | `39.0M` (`3.09`) | `37.708` | `9,043 MiB` | `113.2s` |
| `Hone-Full-BF16` | `19,725,723` | `75.8M` (`6.0`) | `39.2M` (`3.11`) | `37.868` | `9,043 MiB` | `113.7s` |
| `Unlock-H12-DeltaSparse` | `19,725,723` | `75.8M`† (`6.0`) | `39.2M` (`3.11`) | `37.881` | `9,043 MiB` | `114.9s` |
| `Hone-Full-Ternary` (`1.58-bit` gauge + Wishart) | `19,725,723` | `75.8M` (`6.0`) | `38.9M` (`3.08`) | `41.644` | `9,043 MiB` | `155.6s` |
| `Null-H6-EuclideanTernary` (`1.58-bit` un-gauged RTN) | `19,719,707` | `75.8M` (`6.0`) | `38.6M` (`3.06`) | `54.913` | `10,025 MiB` | `102.6s` |
| `Unlock-H11-Butterfly` (`5.57x` fewer exec FLOPs vs Hone / `2.83x` vs Base, `-5.53M` params) | `14,196,123` | `13.6M` (`6.0`) | `6.9M` (`3.05`) | `60.821` | `18,862 MiB` | `3,589.5s`* |
| `Unlock-H14-ImplicitAdjoint` (v1, $m=1$) | `19,725,723` | `75.8M` (`6.0`) | `39.1M` (`3.09`) | `974.118` | `2,883 MiB` | `65.9s` |
| `Unlock-H14-ImplicitAdjoint-v2` (v2, Neumann bypass, $m=2$) | `19,725,723` | `75.8M` (`6.0`) | `37.7M` (`2.98`) | `965.657` | `4,121 MiB` | `75.6s` |

\*`Unlock-H11-Butterfly` LM ran before adding the exact batched dual materialisation fast path (`Q_sub = Butterfly(I_K)^T` + fused GEMM for $N > K$, verified `<1e-12` FP64 parity in `tests/test_hone_cpu.py`).
†`Unlock-H12-DeltaSparse` ran the same `75.8M` dense executed FLOPs/tok (`39.2M` expected-depth FLOPs/tok) as `Hone-Full-BF16` because sub-threshold coordinates were masked after dense projection without sparse-kernel execution or active-fraction FLOP logging in this pilot; `Null-H12-RandomMask` and implied active-fraction FLOP reporting are now added in code for the next run.

Four empirical findings emerge from this single-seed LM pilot:

1. **Gauge + Wishart ternary quantisation (`H2`/`H6`):** `Hone-Full-Ternary` (`41.644`) beats the matched un-gauged Euclidean ternary null (`54.913`) by `-13.27 PPL` (`24.16%` relative reduction) while trailing `Hone-Full-BF16` (`37.868`) by `+9.97%`. On §3's `H2` promotion wording (`2-bit/ternary`), that falls short of both promotion thresholds (`<=8%` vs FP16, `>=25%` vs un-gauged null). The registered `2.1–2.6 bpw` kill band was not run in this pilot and remains untested; the `1.66 bpw` ternary numbers are out-of-band observations and do not clear or trigger that band. In BF16, gauge fixing adds `+0.44 PPL` (`37.868` vs `37.431`).
2. **Proximal projection (`H13`):** `Unlock-H13-ProximalProj` (`36.987`) improved over `Hone-Full-BF16` by `-0.88 PPL` on this single seed and beat un-gauged `Null-H2-NoGauge` (`37.431`), though it has not yet been tested against §3's post-hoc rejection/retry null on certified constraint tasks.
3. **Kill-gate and negative outcomes on `H3`, `H5`, `H11`, `H14a`:** Adaptive depth (`75.8M` executed FLOPs/tok at `K_exec = 6`, `39.2M` expected-depth FLOPs/tok at `K_exp = 3.11`, `37.868` PPL) executed `+100.0%` more dense FLOPs (`+3.4%` even on expected-depth FLOPs) and got worse PPL than fixed depth (`37.9M` executed FLOPs/tok at `K_exec = 3`, `37.541` PPL), meeting the `H3` `<15%` FLOP-savings kill gate. `H5` was `+0.16 PPL` (`+0.42%`) worse than uniform CE (`37.868` vs `37.708`, below §3's `> 1.5%` LM PPL kill gate, while Suite B was degenerate with `w == 1`). `Unlock-H11-Butterfly` (`60.821`) degraded PPL by `+60.6%` (`> 2.5%` kill gate) while reducing executed FLOPs `5.57x` vs `Hone-Full-BF16` (`2.83x` vs `Baseline-Transformer`). The tested single-seed unanchored residual JFB configurations (`H14a`: v1 `m=1` at `974.118` PPL and v2 `m=2` at `965.657` PPL, `K_exp ~ 3`, `K_exec = 6`) failed by stalling at the WikiText-103 BPE-4096 unigram floor (`~6.87` nats) because $h_{k+1} = h_k + \Delta_\theta(h_k, k)$ has $\rho(J_T) \approx 1$ and no per-step input injection $x_0$, so $(I - J_T)^{-1}$ does not converge; this supports not advancing that unanchored JFB setup, while the registered `H14a` conditions (`K >= 8` contractive or reversible formulations, multi-seed, full horizon) remain untested.
4. **Dense vs decoupled memory (`H1`):** The `+5.45 PPL` gap between `Hone-Full-BF16` (`37.868`) and `Baseline-Transformer` (`32.420`) is accounted for by `Null-H1-DenseFFN` (`32.610`): at `19.66M` tokens, putting `11.91M` parameters (`67.6%` of non-embedding weights) into sparsely addressed product-key slots leaves most slots under-trained compared with a dense FFN touching every weight on every token.

## Suite B — Algorithmic multi-step reasoning & associative recall (`1,600` steps, `bs=128`, `seq_len=64`, `seed=42`)

Evaluated over `20` batches (`2,560` examples total: `440` `B1_easy`, `440` `B1_hard`, `420` `B2_1hop`, `420` `B2_3hop`, `840` `B3_fact`) across `MOD_P=23` 1-hop vs 3/4-hop modular chains (`B1`), 1-hop vs 3-hop in-context pointer chasing (`B2`), and `512` static knowledge-base facts (`B3`).

Three statistical properties of this Suite-B draw must be stated upfront before reading the table:

- **`B1_hard` (`n=440`) is at uniform chance:** random guessing over `MOD_P=23` scores `1/23 = 0.0435` (binomial SE `0.0097`). Every arm (`0.029–0.064`) lies within sampling noise of chance.
- **`B2_3hop` (`n=420`) is below trivial heuristics:** outputting the query entity itself scores `0.183` on this 420-example draw (`0.198` on `20,000` draws, SE `0.015`), and outputting the 1-hop value scores `0.162` (`0.198` on `20,000` draws). Every arm (`0.074–0.145`) is below both trivial baselines, so differences among arms on `B1_hard` or `B2_3hop` are noise rather than reasoning gains.
- **`B3_fact` (`n=840`) is training-set recall:** all `512` static KB facts are drawn from the same fixed table during both training and evaluation, so `1.000` measures memorisation of training facts rather than out-of-sample generalisation.
- **`H5` is degenerate on Suite B:** each Suite-B sequence has exactly one supervised target token (all other positions masked by `-100`), forcing $p_{\text{bar}} = p_{\text{err}}$ and $w \equiv 1.0$ identically; `Hone-Full-BF16` and `Null-H5-UniformCE` therefore ran the exact same loss and produced identical outputs (`0.474`).

| Arm | Overall Acc | `B1_hard` (chance `0.043`) | `B2_3hop` (trivial `0.183`) | `B3_fact` (train recall) | $\Delta K$ (hard $-$ easy) |
|---|---:|---:|---:|---:|---:|
| `Baseline-Transformer` | `0.516` | `0.064` | `0.105` | `1.000` | `+0.00` |
| `Null-H2-NoGauge` | `0.500` | `0.039` | `0.074` | `1.000` | `-0.36` |
| `Null-H6-EuclideanTernary` | `0.498` | `0.029` | `0.110` | `1.000` | `-0.30` |
| `Unlock-H12-DeltaSparse` | `0.494` | `0.045` | `0.088` | `1.000` | `-0.13` |
| `Hone-Full-Ternary` (`1.58-bit`) | `0.479` | `0.034` | `0.095` | `1.000` | `-1.00` |
| `Hone-Full-BF16` | `0.474` | `0.036` | `0.100` | `1.000` | `-0.90` |
| `Null-H5-UniformCE` (identical to `Hone-Full-BF16` by construction) | `0.474` | `0.036` | `0.100` | `1.000` | `-0.90` |
| `Null-H3H4-FixedDepth` | `0.449` | `0.045` | `0.107` | `1.000` | `+0.00` |
| `Unlock-H8-WoodburyCtx` | `0.440` | `0.034` | `0.126` | `1.000` | `-1.16` |
| `Unlock-H11-Butterfly` (`5.55x` fewer exec FLOPs vs Hone / `2.82x` vs Base) | `0.397` | `0.054` | `0.145` | `1.000` | `-0.13` |
| `Unlock-H13-ProximalProj` | `0.385` | `0.045` | `0.093` | `1.000` | `+0.12` |
| `Null-H1-DenseFFN` (`3.00x` Hone / `5.89x` Base exec FLOPs) | `0.372` | `0.036` | `0.095` | `1.000` | `+0.19` |
| `Unlock-H14-ImplicitAdjoint` ($m=2$) | `0.368` | `0.036` | `0.090` | `0.994` | `+0.02` |

`Hone-Full-BF16` (`0.474`, `71.1M` executed FLOPs/tok at `K_exec = 6`, vs `36.2M` for `Baseline-Transformer` and `35.5M` for `Null-H3H4-FixedDepth`) beat `Null-H1-DenseFFN` (`0.372`, `213.2M` executed FLOPs/tok at `K_exec = 6`) by `10.2` percentage points overall (`+10.7` pp for `Hone-Full-Ternary`), at `3.00x` fewer executed FLOPs than `Null-H1-DenseFFN` (though `1.96x` more executed FLOPs than `Baseline-Transformer` and `2.00x` more than `Null-H3H4-FixedDepth` because `early_exit_eval=False` executed all `6` refinement steps). Because `B3_fact = 1.000` for both arms and `B1_hard`/`B2_3hop` are at or below chance, that `10.2` pp difference came from the two 1-hop tasks (`B1_easy` and `B2_1hop`) whose per-task columns were omitted from the Dec-10 stdout print line (`benchmarks/train_ablation.py` now prints all five tasks). `Unlock-H12-DeltaSparse` (`0.494`) is `+2.0` pp above `Hone-Full-BF16` (`~1.4 SE` on a single seed, with no random-mask null in this pilot). Adaptive depth (`0.474`, `71.1M` executed FLOPs/tok) beat fixed depth (`0.449`, `35.5M` executed FLOPs/tok) by `2.5` pp overall while executing `2.00x` as many refinement steps, and with negative $\Delta K = -0.90$, showing the halting gate spent more expected depth on learnable 1-hop trajectories than on unlearned 3/4-hop chains.

## Suite H7 + H14b — Wishart-pullback micro-plasticity & verified skill patches

Starting from the trained Suite-B `Hone-Full-BF16` checkpoint (pre-adaptation anchor accuracy `0.4772`, anchor CE `1.54901`, unseen Skill-B accuracy `0.0495`), we adapted `14` core linear layers (`146,432` adapter parameters, `300` steps, single shared learning rate) on `256` new Skill-B associative facts and exported each adapter into a compressed kilobyte skill patch checked against the anchor pullback Gram matrices (`max_anchor_leakage = 0.12`).

| Mode | Post-Anchor Acc | Anchor Retention | Anchor Drop | Anchor CE Drift | Post-Skill-B Acc | Skill-B Gain | Max Spectral Leakage | Patch Size | Verifier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `wishart_orth` ($a_{\text{rel}}=0.05$) | `0.3828` | `80.2%` | `+0.0944` | `+0.3506` | `0.5150` | `+0.4655` | `0.0202` | `181.9 KiB` | `PASS` |
| `random_lora` (matched rank) | `0.1387` | `29.1%` | `+0.3385` | `+1.9032` | `0.2747` | `+0.2252` | `0.2600` | `180.7 KiB` | `REJECT` |
| `a0_collapse` (zero-projector control) | `0.4772` | `100.0%` | `+0.0000` | `+0.0000` | `0.0495` | `+0.0000` | `0.0000` | `1.0 KiB` | zero patch* |

\*In the Dec-10 run, `a0_collapse` logged `h14_patch_verified: true` only because `compute_anchor_leakage_ratio` returns `0.0` on an identically zero `Delta W`. `verify_wishart_skill_patch` now flags `all_zero_patch: true` and rejects degenerate zero patches by default.

Three caveats govern this table:

1. **Kill gate met on anchor retention:** `wishart_orth` retained `0.3828 / 0.4772 = 80.2%` of pre-adaptation anchor accuracy, which falls below §3's registered `95%` kill gate (`< 95%` anchor retention).
2. **Confounded comparison against `random_lora`:** In the Dec-10 pilot, `wishart_orth` had `mean_trace_ratio = 0.5009` vs `1.0` for `random_lora` at a single shared learning rate, so the projector also shrank effective update norm by ~2x without a per-arm LR sweep or a matched-spectrum random-orthogonal control. Both `random_orth_matched` (Haar-random $Q \operatorname{diag}(a/(\lambda_i + a)) Q^\top$ matching `trace_ratio` identically) and optional per-arm `lr_grid` sweeps are now implemented in `hone/plasticity.py` and `benchmarks/train_ablation.py`.
3. **Zero-projector control and integrity scope:** `a0_collapse` is a by-construction full-rank zero-projector control ($P_0 \equiv 0$ whenever all empirical Gram eigenvalues exceed `rank_tol * max_ev`), so `0.0` forgetting and `0.0` learning are algebraic consequences of the construction, not an empirical training finding. Likewise, the Dec-10 patch format used an **unkeyed SHA-256 integrity checksum** over `layers` only (not a cryptographic signature — an adversary able to rewrite both payload and receipt can recompute an unkeyed hash), and the Dec-10 tamper check flipped the final compressed byte (tripping zlib's Adler-32 before reaching SHA-256). `hone/plasticity.py` (`hone-skill-patch-v2`) now hashes canonical receipt metadata plus layers, adds optional keyed HMAC-SHA256 verification (`hmac_key`, `require_hmac`), and `benchmarks/train_ablation.py` + `tests/test_hone_cpu.py` test `sha256_mismatch` directly on re-compressed JSON envelopes.

## Suite H8 — Woodbury fast-weight context compiler scaling (`d_k = d_v = 64`)

Comparing closed-form / incremental streaming Woodbury compilation $\Delta T_{\text{doc}} = V^\top K (K^\top K + \lambda I)^{-1}$ (`8,192 B` fixed FP16 state, `8,192` query FLOPs/tok) against a full quadratic KV-attention control (note: §3 registers matched-byte KV eviction at $T \ge 8,192$, not $L \le 512$ vs un-evicted KV):

| Context Length $L$ | Woodbury Recall | Quadratic KV Recall | State Compression | Query FLOP Ratio (KV / WB) | GPU Query Latency (WB vs KV) |
|---:|---:|---:|---:|---:|---:|
| `16` | `1.000` | `1.000` | `0.50x` | `0.50x` | `0.054 ms` vs `0.119 ms` |
| `32` | `1.000` | `1.000` | `1.00x` | `1.00x` | `0.050 ms` vs `0.111 ms` |
| `64` | `1.000` | `1.000` | `2.00x` | `2.00x` | `0.054 ms` vs `0.107 ms` |
| `128` | `1.000` | `1.000` | `4.00x` | `4.00x` | `0.051 ms` vs `0.113 ms` |
| `256` | `0.889` | `1.000` | `8.00x` | `8.00x` | `0.053 ms` vs `0.122 ms` |
| `512` | `0.393` | `1.000` | `16.00x` | `16.00x` | `0.049 ms` vs `0.124 ms` |

Woodbury compilation achieves `1.000` exact recall up to $L = 2 d_k = 128$ (`4.00x` smaller state, `4.00x` fewer query FLOPs, constant `~0.05 ms` GPU query latency) before hitting the expected $O(d_k)$ linear-capacity phase transition at $L = 256$ (`0.889`) and $L = 512$ (`0.393`).

## Suite C — Zero-dependency C11 SRAM-resident CPU decode engine

JIT-compiled via `gcc -O3 -march=native -shared -fPIC -std=c11 -Wall -Wextra -Werror` with **float parity within `1e-6`** against the FP32 reference (`max_abs_err = 2.38e-7` to `5.96e-7` on synthetic banks, `7.15e-7` on exported weights — this measures C11 LUT matvec vs FP32 matvec on the exact same quantised weights, not ternary-vs-BF16 model accuracy divergence).

The synthetic bank rows below come from a **loop-throughput microbenchmark** using independent random buffers per mode (not an iso-accuracy comparison) and in the Dec-10 run compared only against C11 loops without BLAS or INT8 baselines (NumPy BLAS FP32, NumPy INT8 reference, and BF16 float-parity checks are now added in `benchmarks/bench_c11_cpu.py`). Headline speedups against the fastest baseline on each host are **`3.99x` vs FP32 on desktop** (`1,391.97` vs `349.32 tok/s`) and **`1.93x` vs BF16 on Xeon** (`584.86` vs `302.62 tok/s`).

| Benchmark & Host | Mode | Eff. bpw | Weight Footprint | DRAM Reduction | Throughput | Speedup vs Fastest FP/BF16 | Actual Mem BW |
|---|---|---:|---:|---:|---:|---:|---:|
| Local x86_64 (`12.58M` bank) | `FP32` (C11 loop) | `32.00` | `48.00 MiB` | `1.00x` | `349.32 tok/s` | `1.000x` | `17.58 GB/s` |
| Local x86_64 (`12.58M` bank) | `BF16` (C11 loop) | `16.00` | `24.00 MiB` | `2.00x` | `178.31 tok/s` | `0.510x` | `4.49 GB/s` |
| Local x86_64 (`12.58M` bank) | `Hone-Q2-LUT` | `2.06` | `3.09 MiB` | `15.52x` | `1,185.02 tok/s` | `3.392x` (vs FP32) | `3.84 GB/s` |
| Local x86_64 (`12.58M` bank) | `Hone-Ternary5-LUT` | `1.67` | `2.51 MiB` | `19.14x` | `1,391.97 tok/s` | `3.985x` (vs FP32) | `3.66 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `FP32` (C11 loop) | `32.00` | `96.00 MiB` | `1.00x` | `182.00 tok/s` | `0.601x` | `18.32 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `BF16` (C11 loop) | `16.00` | `48.00 MiB` | `2.00x` | `302.62 tok/s` | `1.000x` | `15.23 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `Hone-Q2-LUT` | `2.06` | `6.19 MiB` | `15.52x` | `449.12 tok/s` | `1.484x` (vs BF16) | `2.91 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `Hone-Ternary5-LUT` | `1.67` | `5.02 MiB` | `19.14x` | `584.86 tok/s` | `1.933x` (vs BF16) | `3.08 GB/s` |
| H200 Host Xeon (`15` quantised layers / `5.77M` weights, post-hoc export*) | `Hone-Ternary5-LUT` | `1.66` | `1.14 MiB` (subset vs `22.00 MiB`) | `19.27x` (subset) | `2,004.73 steps/s` (vs `1,580.04`) | `1.269x` (vs FP32) | — |

\* **Exported-weights provenance and whole-model footprint:** In Job 4 (`--only-suite h7_h8_c11`), no QAT `Hone-Full-Ternary` checkpoint was in memory, so the runner took the vocab-256 Suite-B `Hone-Full-BF16` anchor (`17,759,643` total params), flipped all `15` `GaugeQuantLinear` layers (including `core.memory.q_proj`) to `quant_mode="ternary"` post-hoc, and did not evaluate post-ternarisation accuracy (`benchmarks/train_ablation.py` now records `checkpoint_source` and evaluates Suite-B accuracy before and after post-hoc ternarisation). Quantising those `15` layers (`5,767,168` weights = `32.47%` of the Suite-B model) compresses that subset `19.27x` (`22.000 MiB -> 1.142 MiB`), giving a **whole-model footprint** of `46.889 MiB` (`1.44x` vs `67.748 MiB` all-FP32 when embeddings and the `11.91M`-param product-key memory stay FP32, or `24.016 MiB` / `2.82x` if non-quantised parameters are stored in BF16). For the native vocab-4096 LM `Hone-Full-Ternary` model (`19,725,723` params, `14` core layers = `5,701,632` weights = `28.90%`), the subset compresses `19.27x` (`21.750 MiB -> 1.129 MiB`) and the whole model compresses from `75.248 MiB` to `54.626 MiB` (`1.38x` with FP32 rest) or `27.877 MiB` (`2.70x` with BF16 rest).

## Strict pre-registration verdict ledger (`H1–H14`, single-seed pilot)

Scored strictly against [`docs/PREREGISTRATION.md`](PREREGISTRATION.md) §3 (all pilot outcomes are provisional on `seed=42`; no hypothesis is promoted):

| Hypothesis | Strict §3 Pilot Status | Exact Pilot Evidence & Gaps |
|---|---|---|
| `H1` (Decoupled memory) | **`NOT TESTED AS REGISTERED`** | Suite B `B3_fact = 1.000` is training-set recall across all arms; `B1_hard`/`B2_3hop` are at/below chance (`+10.2` pp overall vs dense null is from 1-hop tasks). Suite A `19.66M`-token LM trails `Null-H1-DenseFFN` by `+5.26 PPL` on 1 seed. |
| `H2` (Canonical spherical gauge) | **`PROMOTION NOT MET / KILL UNTESTED AT 2.1–2.6 BPW`** | At `1.66 bpw` ternary, degradation vs BF16 is `+9.97%` (misses `<=8%` promotion) and the matched reduction vs un-gauged ternary null (`54.913` vs `41.644`) is `24.16%` (misses `>=25%` promotion); no `2.1–2.6 bpw` arm was run, so the registered `2.1–2.6 bpw` kill band is untested (the out-of-band ternary comparison does not clear that band); BF16 adds `+0.44 PPL`; single seed. |
| `H3` (Adaptive-depth refinement) | **`KILL-GATE MET (LM PILOT)`** | LM adaptive executed `75.8M` FLOPs/tok (`K_exec=6.0`, `39.2M` expected-depth FLOPs/tok at `K_exp=3.11`, `37.868 PPL`) vs fixed `37.9M` executed FLOPs/tok (`K_exec=3.0`, `37.541 PPL`) — `+100.0%` executed FLOPs (`+3.4%` expected-depth) and worse PPL, meeting `<15%` FLOP-savings kill gate. Suite B `0.474` (`71.1M` exec FLOPs/tok) vs `0.449` (`35.5M` exec FLOPs/tok) has negative $\Delta K = -0.90$. |
| `H4` (Continuous latent reasoning) | **`NOT TESTED AS REGISTERED`** | No `K=1` single-step codec null or discrete CoT comparison was run in this pilot. |
| `H5` (Surprise-weighted MDL loss) | **`NOT TESTED AS REGISTERED`** | LM `+0.16 PPL` (`+0.42%`) vs uniform CE is below §3's `> 1.5%` PPL kill gate; Suite B arms are identical by construction (`1` supervised token/seq $\Rightarrow w \equiv 1$), so hard-boundary gain was not measured, and no scrambled-weight null was run. |
| `H6` (Low-bit + C11 SRAM LUT) | **`NOT TESTED AS REGISTERED`** | Dec-10 pilot had no INT8 baseline or J/tok hardware power telemetry; parity is float parity (`2.4e-7–7.2e-7`) vs FP32 reference, not exact integer-oracle bit agreement. |
| `H7` (Wishart micro-plasticity) | **`KILL-GATE MET (SINGLE-SEED PILOT)`** | Anchor retention `0.3828 / 0.4772 = 80.2% < 95%` registered kill gate; Dec-10 pilot lacked matched-spectrum random-orthogonal null and per-arm LR sweep (both now added in code). |
| `H8` (Woodbury context compiler) | **`NOT TESTED AS REGISTERED`** | Swept $L \le 512$ vs full KV rather than matched-byte KV eviction at $T \ge 8,192$; recall falls to `0.889` at $L=256$ and `0.393` at $L=512$. |
| `H9`, `H10` (Multigrid & data-gauge) | **`UNIT-VERIFIED INTERFACE ONLY`** | Exact adjointness, $RP=I$, and projective invariance verified in `tests/test_hone_cpu.py`; not yet tested in training. |
| `H11` (Cayley-Butterfly linear) | **`KILL-GATE MET (LM PILOT)`** | LM `60.821` vs `37.868` (`+60.6% > 2.5%` kill gate); no low-rank/pruned null; Suite B `B2_3hop = 0.145` is below trivial baselines (`0.183`). |
| `H12` (Delta-sparse propagation) | **`NOT TESTED AS REGISTERED`** | Same `75.8M` dense executed FLOPs/tok (`39.2M` expected-depth) in both arms, no active-fraction FLOP accounting in receipt, no random coordinate-masking null (`Null-H12-RandomMask` now added); Suite B `+2.0` pp is `~1.4 SE` on 1 seed. |
| `H13` (Proximal projection) | **`NOT TESTED AS REGISTERED`** | No post-hoc rejection/tool-retry null or certified constraint suite run; single-seed LM improved `-0.88 PPL` while Suite B dropped `0.474 -> 0.385`. |
| `H14a` (Implicit-adjoint JFB) | **`TESTED CONFIGS FAILED / REGISTERED GATE UNTESTED`** | Tested single-seed unanchored residual JFB configurations (`v1 m=1`, `v2 m=2`, `K~3`) stalled at the WikiText-103 unigram entropy floor (`974.1` / `965.7 PPL`); registered `H14a` conditions (`K >= 8`, contractive or reversible formulations, multi-seed) remain untested. |
| `H14b` (Verified kilobyte patches) | **`NOT TESTED AS REGISTERED`** | Single-skill patch only (no 4-skill composition vs uncertified patch-sum null); Dec-10 tamper test tripped zlib Adler-32 rather than SHA-256; unkeyed checksum is not a cryptographic signature. |

## Reproducing locally

```bash
# Full 3-mode isolated CPU verification suite (d=64, <300 MiB test delta RSS)
python3 -I -B tests/test_hone_cpu.py
python3 -I -O -B tests/test_hone_cpu.py
python3 -I -B -W error tests/test_hone_cpu.py

# Local C11 SRAM-resident CPU decode benchmark (includes BLAS FP32 & INT8 reference rows)
python3 -I -B benchmarks/bench_c11_cpu.py --n-mats 24 --M 1024 --K 512 --passes 30

# Scale-1 GPU controlled ablation suite
python3 -I -B benchmarks/train_ablation.py --scale scale1 --device cuda --lm-steps 1200 --algo-steps 1600 --h7-steps 300
```
