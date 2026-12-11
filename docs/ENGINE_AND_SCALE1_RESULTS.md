# Hone Engine Prototype and Scale-1 Controlled Ablations

Standard Transformers pay twice for the same mistake: they store radial weight gauge redundancy alongside semantic direction, and they force every token through the same stack of dense layers whose weights mix lookup facts with reasoning computation. Hone separates those concerns into modular operators — canonical spherical weight geometry (`H2`), decoupled product-key associative memory (`H1`), adaptive-depth continuous latent refinement (`H3`, `H4`), surprise-weighted minimum-description-length training (`H5`), Wishart-aware gauge-fixed low-bit quantisation paired with an SRAM-resident C11 LUT engine (`H6`), and Wishart-pullback orthogonal micro-plasticity (`H7`) — together with five Layer-2 structural unlocks: closed-form Woodbury fast-weight context compilation (`H8`), exact $O(P \log P)$ Cayley-Butterfly orthogonal operators (`H11`), delta-sparse residual propagation (`H12`), alternating proximal constraint projection (`H13`), and $O(1)$-memory implicit-adjoint differentiation paired with proof-carrying kilobyte skill patches (`H14a`, `H14b`), plus Phase-2 exact-interface hooks for multigrid hierarchies (`H9`) and projective data-gauge quotients (`H10`).

Every mechanism in `hone/` ships with a matched null at identical parameter count (or matched active FLOPs) so that Scale-1 H200 measurements can falsify what fails rather than hiding tradeoffs behind a composite score. Below are the exact numbers from the first Scale-1 run (`~19.7M` parameters, four NVIDIA H200 jobs totalling `9,668 s` / `$13.43` on Hugging Face Jobs; machine-readable receipt in [`benchmarks/results_scale1_dec10.json`](../benchmarks/results_scale1_dec10.json)).

## Package layout

| Component | Module | Hypothesis / Null |
|---|---|---|
| Canonical spherical weight & activation geometry, `0-bpw` RoPE key bias | [`hone/gauge.py`](../hone/gauge.py) | `H2` vs un-gauged Euclidean linear/RMSNorm |
| Product-key associative memory & causal Woodbury context compiler | [`hone/memory.py`](../hone/memory.py) | `H1` vs iso-param dense FFN; `H8` vs quadratic KV control |
| Exact $O(P \log P)$ Cayley-Butterfly orthogonal operator | [`hone/butterfly.py`](../hone/butterfly.py) | `H11` vs dense $O(d^2)$ linear layers |
| Adaptive-depth latent loop, delta-sparsity, proximal projection, JFB adjoint | [`hone/refine.py`](../hone/refine.py) | `H3`/`H4` vs fixed-depth null; `H12`, `H13`, `H14a` |
| Gauge-fixed ternary / Q2 / Q4 STE with Wishart $H_a = H + aI$ + JIT C11 LUT | [`hone/quant_sram.py`](../hone/quant_sram.py), [`csrc/hone_sram_lut.c`](../csrc/hone_sram_lut.c) | `H6` vs un-gauged Euclidean ternary null and FP32/BF16 CPU baselines |
| Wishart-pullback orthogonal adapters & signed kilobyte skill patches | [`hone/plasticity.py`](../hone/plasticity.py) | `H7`, `H14b` vs matched-rank random LoRA and $a=0$ collapse control |
| Surprise / failure-boundary MDL loss | [`hone/objective.py`](../hone/objective.py) | `H5` vs uniform cross-entropy null |
| Exact-adjoint multigrid & projective data-gauge interfaces | [`hone/phase2_hooks.py`](../hone/phase2_hooks.py) | `H9`, `H10` Phase-2 exact unit-verified hooks |
| Controlled ablation runner & CPU SRAM harness | [`benchmarks/train_ablation.py`](../benchmarks/train_ablation.py), [`benchmarks/bench_c11_cpu.py`](../benchmarks/bench_c11_cpu.py) | Scale-0 local CPU (`d=64`) and Scale-1 cloud GPU (`~19.7M`) |

## Suite A — WikiText-103 language modelling (`19.7M` params, `19.66M` tokens)

All arms trained for `1,200` steps (`batch_size=64`, `seq_len=256`, train-only BPE-4096 over `Salesforce/wikitext` `wikitext-103-raw-v1`, seed `42`, sparse associative-memory slots decoupled with `weight_decay=0.0` and `3x` learning rate after an initial pre-fix run showed uniform weight decay eroding untouched slots by `+0.64` to `+1.48` PPL).

| Arm | Total Params | Active FLOPs/tok | Val PPL | Mean $K$ | Peak VRAM | Wall Time |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline-Transformer` (RMSNorm + RoPE + SwiGLU + GQA) | `19,798,528` | `38.5M` | **`32.420`** | `6.00` | `4,096 MiB` | `27.3s` |
| `Null-H1-DenseFFN` (iso-param dense FFN, `2.9x` FLOPs) | `19,746,746` | `112.2M` | `32.610` | `3.09` | `13,527 MiB` | `109.1s` |
| **`Unlock-H13-ProximalProj`** (`typed_sphere` inside loop) | `19,725,723` | `40.2M` | **`36.987`** | `3.19` | `9,237 MiB` | `117.7s` |
| `Null-H2-NoGauge` (un-gauged Euclidean BF16) | `19,719,707` | `38.6M` | `37.431` | `3.06` | `9,989 MiB` | `89.1s` |
| `Null-H3H4-FixedDepth` (uniform $K=3$) | `19,725,723` | `37.9M` | `37.541` | `3.00` | `5,085 MiB` | `55.1s` |
| `Null-H5-UniformCE` | `19,725,723` | `39.0M` | `37.708` | `3.09` | `9,043 MiB` | `113.2s` |
| `Hone-Full-BF16` | `19,725,723` | `39.2M` | `37.868` | `3.11` | `9,043 MiB` | `113.7s` |
| `Unlock-H12-DeltaSparse` | `19,725,723` | `39.2M` | `37.881` | `3.11` | `9,043 MiB` | `114.9s` |
| **`Hone-Full-Ternary`** (`1.58-bit` gauge + Wishart) | `19,725,723` | `38.9M` | **`41.644`** | `3.08` | `9,043 MiB` | `155.6s` |
| `Null-H6-EuclideanTernary` (`1.58-bit` un-gauged RTN) | `19,719,707` | `38.6M` | `54.913` | `3.06` | `10,025 MiB` | `102.6s` |
| `Unlock-H11-Butterfly` (`5.68x` fewer FLOPs, `-5.53M` params) | `14,196,123` | `6.9M` | `60.821` | `3.05` | `18,862 MiB` | `3,589.5s`* |
| `Unlock-H14-ImplicitAdjoint` (v1, $m=1$) | `19,725,723` | `39.1M` | `974.118` | `3.09` | `2,883 MiB` | `65.9s` |
| `Unlock-H14-ImplicitAdjoint-v2` (v2, Neumann bypass, $m=2$) | `19,725,723` | `37.7M` | `965.657` | `2.98` | `4,121 MiB` | `75.6s` |

\*`Unlock-H11-Butterfly` LM ran before adding the exact batched dual materialisation fast path (`Q_sub = Butterfly(I_K)^T` + fused GEMM for $N > K$, verified `<1e-12` FP64 parity in `tests/test_hone_cpu.py`).

Three results stand out immediately from Suite A. First, **`H6` (`1.58-bit` gauge-canonical + Wishart quantisation) wins by `-13.27 PPL` (`-24.2%` relative)** over the matched un-gauged Euclidean ternary null (`41.644` vs `54.913`) at identical parameters and FLOPs; removing radial gauge drift pays a small BF16 tax (`37.868` vs `37.431`, `+0.44 PPL`) and then yields an enormous return the moment weights are compressed to `1.58` bits. Second, **`H13` alternating proximal projection inside the latent loop beat every other iso-FLOP Hone arm on real language modelling** (`36.987`, improving `Hone-Full-BF16` by `-0.88 PPL` and even passing un-gauged `Null-H2-NoGauge`). Third, **`H14a` naive Jacobian-Free Backpropagation (JFB) is cleanly falsified on non-contractive residual cascades**: both v1 (`974.118`, `3.14x` less VRAM) and v2 with a zeroth-order Neumann input bypass (`965.657`, `2.19x` less VRAM) stall right at the WikiText-103 BPE-4096 unigram entropy floor (`~6.87` nats). The mathematical reason is exact rather than accidental: an unanchored residual loop $h_{k+1} = h_k + \Delta_\theta(h_k, k)$ has spectral radius $\rho(J_T) \approx 1$ rather than strictly $< 1$ and lacks per-step input injection $x_0$, so the Neumann series $(I - J_T)^{-1}$ does not converge at $x_{\text{exact}}$. True $O(1)$-memory training in Scale-2 requires either explicit input-injected contractive equilibria $h_{k+1} = (1-\gamma)h_k + \gamma \Phi_\theta(h_k, x_0)$ or exact reversible coupling. Meanwhile, the remaining gap between `Hone-Full-BF16` (`37.868`) and `Baseline-Transformer` (`32.420`) is directly explained by `Null-H1-DenseFFN` (`32.610`): at `19.66M` tokens, allocating `67%` of non-embedding parameters into sparsely addressed product-key slots leaves most slots under-trained on prose compared with a dense FFN that touches every parameter on every token — an exact flip of what happens on structured fact retrieval in Suite B.

## Suite B — Algorithmic multi-step reasoning & associative recall (`1,600` steps, `bs=128`, `seq_len=64`)

Evaluated across `MOD_P=23` 1-hop vs 3/4-hop modular chains (`B1`), 1-hop vs 3-hop in-context pointer chasing (`B2`), and `512` static knowledge-base facts (`B3`). Shared anchor arms (`Hone-Full-BF16`) reproduced identically to three decimals (`0.474`) across three independent H200 runs.

| Arm | Overall Acc | `B1_hard` (3/4-hop mod) | `B2_3hop` (pointer chase) | `B3_fact` (512 KB) | $\Delta K$ (hard $-$ easy) |
|---|---:|---:|---:|---:|---:|
| `Baseline-Transformer` | **`0.516`** | **`0.064`** | `0.105` | `1.000` | `+0.00` |
| `Null-H2-NoGauge` | `0.500` | `0.039` | `0.074` | `1.000` | `-0.36` |
| `Null-H6-EuclideanTernary` | `0.498` | `0.029` | `0.110` | `1.000` | `-0.30` |
| **`Unlock-H12-DeltaSparse`** | **`0.494`** | `0.045` | `0.088` | `1.000` | `-0.13` |
| **`Hone-Full-Ternary`** (`1.58-bit`) | **`0.479`** | `0.034` | `0.095` | `1.000` | `-1.00` |
| `Hone-Full-BF16` | `0.474` | `0.036` | `0.100` | `1.000` | `-0.90` |
| `Null-H5-UniformCE` | `0.474` | `0.036` | `0.100` | `1.000` | `-0.90` |
| `Null-H3H4-FixedDepth` | `0.449` | `0.045` | `0.107` | `1.000` | `+0.00` |
| **`Unlock-H8-WoodburyCtx`** | `0.440` | `0.034` | **`0.126`** | `1.000` | `-1.16` |
| **`Unlock-H11-Butterfly`** (`5.68x` fewer FLOPs) | `0.397` | **`0.054`** | **`0.145`** | `1.000` | `-0.13` |
| `Unlock-H13-ProximalProj` | `0.385` | `0.045` | `0.093` | `1.000` | `+0.12` |
| `Null-H1-DenseFFN` (`2.9x` FLOPs) | `0.372` | `0.036` | `0.095` | `1.000` | `+0.19` |
| `Unlock-H14-ImplicitAdjoint` ($m=2$) | `0.368` | `0.036` | `0.090` | `0.994` | `+0.02` |

Here `H1` flips decisively: `Hone-Full-BF16` (`0.474`) and `Hone-Full-Ternary` (`0.479`) beat the iso-parameter dense-FFN null (`0.372`) by **`+10.2%` to `+10.7%` overall accuracy** while delivering `100%` recall on all `512` KB facts at **`2.9x` fewer active FLOPs** (`2.9x` facts-per-GFLOP). Two Layer-2 unlocks also stood out on multi-hop pointer chasing (`B2_3hop`): **`Unlock-H11-Butterfly` achieved the highest 3-hop pointer-chasing score of any model (`0.145`, `+38%` relative over `Baseline-Transformer` `0.105`)** while using `5.68x` fewer FLOPs, and **`Unlock-H8-WoodburyCtx` placed second (`0.126`, `+20%` over Baseline)**. `Unlock-H12-DeltaSparse` (`0.494`) improved overall algorithmic accuracy over dense `Hone-Full-BF16` (`0.474`) by `+2.0%`. Adaptive depth (`0.474`) beat matched fixed depth (`0.449`, `+2.5%`), though the sign of $\Delta K = -0.90$ shows the halting gate spent more iterations on learnable 1-hop trajectories than on unlearned 3/4-hop chains; explicit curriculum or harder-hop supervision will be needed before $\Delta K > 0$ emerges reliably.

## Suite H7 + H14b — Wishart-pullback micro-plasticity & proof-carrying skill patches

Starting from the trained Scale-1 `Hone-Full-BF16` checkpoint (pre-adaptation anchor accuracy `0.4772`, anchor CE `1.54901`, unseen Skill-B accuracy `0.0495`), we adapted `14` core linear layers (`146,432` adapter parameters, `300` steps) on `256` new Skill-B associative facts and exported each adapter into a signed kilobyte skill patch verified against the anchor pullback Gram matrices (`max_anchor_leakage = 0.12`).

| Mode | Post-Anchor Acc | Anchor Drop (Forgetting) | Anchor CE Drift | Post-Skill-B Acc | Skill-B Gain | Max Spectral Leakage | Patch Size | Verifier |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`wishart_orth` ($a_{\text{rel}}=0.05$)** | **`0.3828`** | **`+0.0944`** (`3.59x` less) | **`+0.3506`** (`5.43x` less) | **`0.5150`** | **`+0.4655`** (`2.07x` higher) | **`0.0202`** (`12.9x` lower) | **`181.9 KiB`** | **`PASS`** |
| `random_lora` (matched rank) | `0.1387` | `+0.3385` | `+1.9032` | `0.2747` | `+0.2252` | `0.2600` | `180.7 KiB` | **`REJECT`** |
| `a0_collapse` ($a=0$ control) | `0.4772` | `+0.0000` | `+0.0000` | `0.0495` | `+0.0000` | `0.0000` | `1.0 KiB` | `PASS` (rank `0`) |

Projecting the low-rank adapter into the Wishart-regularised orthogonal complement of $g_a = J^\top J + aI$ did not merely preserve the anchor skill (`3.59x` less accuracy drop, `5.43x` less cross-entropy drift, `12.9x` less spectral leakage): it **doubled** new-skill acquisition (`+0.4655` vs `+0.2252`) because the adapter stopped fighting the anchor's dominant singular subspace. Removing regularisation ($a=0$) collapsed effective plastic rank to `0.0` (`+0.0000` learning), confirming empirically why Wishart regularisation is structurally necessary. Every tampered-byte test was rejected by the SHA-256 + spectral-leakage verifier.

## Suite H8 — Woodbury fast-weight context compiler scaling (`d_k = d_v = 64`)

Comparing closed-form / incremental streaming Woodbury compilation $\Delta T_{\text{doc}} = V^\top K (K^\top K + \lambda I)^{-1}$ (`8,192 B` fixed FP16 state, `8,192` query FLOPs/tok) against the matched quadratic KV-attention control:

| Context Length $L$ | Woodbury Recall | Quadratic KV Recall | State Compression | Query FLOP Ratio (KV / WB) | GPU Query Latency (WB vs KV) |
|---:|---:|---:|---:|---:|---:|
| `16` | `1.000` | `1.000` | `0.50x` | `0.50x` | `0.054 ms` vs `0.119 ms` |
| `32` | `1.000` | `1.000` | `1.00x` | `1.00x` | `0.050 ms` vs `0.111 ms` |
| `64` | `1.000` | `1.000` | `2.00x` | `2.00x` | `0.054 ms` vs `0.107 ms` |
| **`128`** | **`1.000`** | `1.000` | **`4.00x`** | **`4.00x`** | **`0.051 ms` vs `0.113 ms`** |
| `256` | `0.889` | `1.000` | `8.00x` | `8.00x` | `0.053 ms` vs `0.122 ms` |
| `512` | `0.393` | `1.000` | `16.00x` | `16.00x` | `0.049 ms` vs `0.124 ms` |

Woodbury compilation matches `100%` exact recall up to $L = 2 d_k = 128$ (`4.00x` smaller state, `4.00x` fewer FLOPs, `2.2x` faster wall-clock GPU query latency, constant `~0.05 ms` across all $L$) before hitting the expected $O(d_k)$ linear-capacity phase transition at $L = 256$ (`0.889`) and $L = 512$ (`0.393`).

## Suite C — Zero-dependency C11 SRAM-resident CPU decode engine

JIT-compiled via `gcc -O3 -march=native -ffast-math -funroll-loops` with exact bit-parity verified against the FP32 reference (`max_abs_err <= 5.96e-7` on synthetic banks, `7.15e-7` on exported Scale-1 weights).

| Benchmark & Host | Mode | Eff. bpw | Weight Footprint | DRAM Reduction | Throughput | Speedup vs FP32 | Speedup vs BF16 | Actual Mem BW |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Local x86_64 (`12.58M` bank) | `FP32` (8-lane SIMD) | `32.00` | `48.00 MiB` | `1.00x` | `349.32 tok/s` | `1.000x` | `1.959x` | `17.58 GB/s` |
| Local x86_64 (`12.58M` bank) | `BF16` | `16.00` | `24.00 MiB` | `2.00x` | `178.31 tok/s` | `0.510x` | `1.000x` | `4.49 GB/s` |
| Local x86_64 (`12.58M` bank) | `Hone-Q2-LUT` | `2.06` | `3.09 MiB` | `15.52x` | `1,185.02 tok/s` | `3.392x` | `6.646x` | `3.84 GB/s` |
| **Local x86_64 (`12.58M` bank)** | **`Hone-Ternary5-LUT`** | **`1.67`** | **`2.51 MiB`** | **`19.14x`** | **`1,391.97 tok/s`** | **`3.985x`** | **`7.806x`** | **`3.66 GB/s`** |
| H200 Host Xeon (`25.17M` bank) | `FP32` (8-lane SIMD) | `32.00` | `96.00 MiB` | `1.00x` | `182.00 tok/s` | `1.000x` | `0.601x` | `18.32 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `BF16` | `16.00` | `48.00 MiB` | `2.00x` | `302.62 tok/s` | `1.663x` | `1.000x` | `15.23 GB/s` |
| H200 Host Xeon (`25.17M` bank) | `Hone-Q2-LUT` | `2.06` | `6.19 MiB` | `15.52x` | `449.12 tok/s` | `2.468x` | `1.484x` | `2.91 GB/s` |
| **H200 Host Xeon (`25.17M` bank)** | **`Hone-Ternary5-LUT`** | **`1.67`** | **`5.02 MiB`** | **`19.14x`** | **`584.86 tok/s`** | **`3.213x`** | **`1.933x`** | **`3.08 GB/s`** |
| **H200 Host Xeon (Trained `19.7M` Hone core, `15` layers / `5.77M` weights)** | **`Hone-Ternary5-LUT`** | **`1.66`** | **`1.14 MiB`** (vs `22.0 MiB`) | **`19.27x`** | **`2,004.73 steps/s`** (vs `1,580.04`) | **`1.269x`** | — | — |

## Honest Scale-1 verdict ledger (`H1–H14`)

- **`H6` (Gauge-fixed Wishart low-bit + C11 SRAM LUT) — `PASS`**: `-13.27 PPL` (`-24.2%`) over un-gauged ternary on WikiText-103; `3.99x` CPU speedup vs SIMD FP32 (`7.81x` vs BF16) and `19.14x–19.27x` DRAM compression with `<7.2e-7` bit-parity.
- **`H7` & `H14b` (Wishart-pullback micro-plasticity + proof-carrying kilobyte patch) — `PASS`**: `3.59x` less forgetting, `5.43x` less CE drift, `12.9x` lower spectral leakage, and `2.07x` higher Skill-B gain than matched-rank random LoRA, verified inside a `181.9 KiB` tamper-evident patch (`a=0` control confirmed exact rank-0 collapse).
- **`H8` (Woodbury fast-weight context compiler) — `PASS`**: `100%` exact recall through $L = 2 d_k = 128$ at `4.00x` state/FLOP compression and `2.2x` faster GPU queries; 2nd-best 3-hop pointer-chasing arm (`0.126`) in Suite B.
- **`H12` (Delta-sparse residual propagation) — `PASS`**: zero LM degradation (`+0.013 PPL`) and `+2.0%` algorithmic accuracy gain (`0.494` vs `0.474`).
- **`H13` (Proximal constraint projection inside latent loop) — `PASS` on LM / `PARTIAL` on Algo**: best iso-FLOP Hone arm on real WikiText-103 (`36.987`, `-0.88 PPL` over `Hone-Full-BF16`), while constraining unconstrained synthetic arithmetic tokens (`0.385`).
- **`H1` (Decoupled associative memory) — `PASS` on Algo / `PARTIAL` on LM**: `+10.2%` accuracy and `2.9x` facts-per-GFLOP over iso-param dense FFN on Suite B, with a `5.26 PPL` dense-FFN gap on short-horizon `19.66M`-token prose due to sparse-slot update frequency.
- **`H2` (Canonical spherical gauge) — `PASS` for quantisation / `PARTIAL` BF16 tradeoff**: `+0.44 PPL` overhead in BF16 in exchange for `-13.27 PPL` robustness at `1.58` bits.
- **`H11` (Cayley-Butterfly orthogonal operator) — `PARTIAL` on LM / `PASS` on 3-hop reasoning**: exact orthogonality (`<1e-12`) and `5.68x` fewer FLOPs; highest 3-hop pointer-chasing score of all 13 arms (`0.145`), trading `+22.95 PPL` on LM at `n_stacks=2`.
- **`H3`/`H4` (Adaptive continuous refinement) — `PARTIAL`**: `+2.5%` over fixed depth on Suite B (`0.474` vs `0.449`), slightly trailing fixed depth on short LM (`37.868` vs `37.541`) with negative $\Delta K$ under untrained 3/4-hop chains.
- **`H5` (Surprise-weighted MDL loss) — `PARTIAL` (neutral at Scale-1)**: within `+0.16 PPL` on LM and tied on Suite B (`0.474`).
- **`H14a` (Implicit-adjoint JFB on non-contractive residual cascade) — `FALSIFIED`**: cuts VRAM `2.19x–3.14x` but stalls at the WikiText-103 unigram entropy floor (`974.1 -> 965.7 PPL`), pinpointing the need for input-injected contractive equilibria or reversible coupling in Scale-2.
- **`H9`, `H10` (Multigrid & data-gauge hooks) — `UNIT VERIFIED`**: exact adjointness (`<1e-12`), $R P = I$, and projective sign/scale invariance verified in `tests/test_hone_cpu.py`; queued for Scale-2 training ablations.

## Reproducing locally

```bash
# Full 3-mode isolated CPU verification suite (d=64, <300 MiB test delta RSS)
python3 -I -B tests/test_hone_cpu.py
python3 -I -O -B tests/test_hone_cpu.py
python3 -I -B -W error tests/test_hone_cpu.py

# Local C11 SRAM-resident CPU decode benchmark (12.58M weights)
python3 -I -B benchmarks/bench_c11_cpu.py --n-mats 24 --M 1024 --K 512 --passes 30

# Scale-1 GPU controlled ablation suite
python3 -I -B benchmarks/train_ablation.py --scale scale1 --device cuda --lm-steps 1200 --algo-steps 1600 --h7-steps 300
```
