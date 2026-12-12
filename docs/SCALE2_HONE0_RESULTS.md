# Scale-2 Hone-0: Braided 131M Prototype, Contractive Implicit-Adjoint Falsification, and End-to-End CPU SRAM Execution

This document records the first Scale-2 (`~131M` parameter) end-to-end build of `Hone-0`, together with the steelman repair test of `H14a` that preceded it and the local CPU SRAM execution benchmark on the trained `1.67 bpw` binary.

Two boundary conditions apply to everything below. First, every training run here is **single-seed (`seed = 42`)**, which is `1/3` of the pre-registered Scale-2 seed count (`S >= 3`). Under `docs/PREREGISTRATION.md` Section 3, none of these measurements promote or kill a hypothesis on their own; they are provisional measurements accompanied by a machine-readable `gate_check.py`-compatible file (`benchmarks/scale2_gate_measurements_dec10.json`). Second, the trained binary weights (`32.08 MiB`) and skill patch (`301.93 KiB`) are staged locally with SHA-256 receipts and are **not** committed to git (`WEIGHTS=0` in repository) or uploaded to public Hub yet.

---

## 1. Phase 1: Contractive Steelman Repair Test of `H14a` (Implicit Fixed-Point Training)

Scale-1 falsified unguarded `H14a` (1-step Jacobian-free backpropagation on a non-contractive residual loop stuck near the `992.6` unigram floor). Because a non-contractive loop violates the Banach hypothesis in `lean/HoneCore/ContractiveRefinement.lean`, we tested a regularized repair before excluding it from Scale-2: **`H14a-Contractive`**, which applies per-layer spectral-norm capping (`contractive_spec_bound = 2.5`), feedback scaling (`gamma in {0.65, 0.80}`), Banach residual damping (`alpha = 0.8`), and `m in {1, 2}` warm-started phantom gradient steps, plus an unrolled control isolating the operator constraint from phantom truncation.

**Scale-1 WT103 benchmark (`19.7M` params, `1,200` steps, `19.66M` tokens, `K_exec = 6` executed forward steps across all arms = `75.8M` non-emb FLOPs/tok, unigram floor `992.62` PPL; job `ahrazzle/6b1b890b7e960a4a6336e5f3`, `566s` H200 = `$0.79`):**

| Arm | Val PPL | Delta vs Ref | Peak CUDA (MiB) | VRAM Cut | Mean $q$ | Legacy $J^\top$ iter | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `Hone-Full-BF16` (explicit unrolled ref, $K_{\text{exec}}=6$, $\bar{K}_{\text{exp}}=3.15$) | `50.095` | `0.000` | `9,044.2` | `1.00x` | — | — | reference |
| `H14a-Contractive-g080-Unrolled` (regularized, full BPTT) | `53.437` | `+3.342` | `8,867.5` | `1.02x` | `0.9034` | `1.1534` | isolates constraint cost |
| `H14a-Contractive-g080-m2` (best implicit, 2-step phantom) | `58.120` | `+8.025` | `3,956.9` | `2.29x` | `0.7375` | `0.9365` | **KILL (`> +1.5` PPL)** |
| `H14a-Contractive-g065-m1` (1-step phantom) | `62.550` | `+12.456` | `2,729.2` | `3.31x` | `0.6753` | `0.9531` | **KILL (`> +1.5` PPL)** |
| `H14a-Contractive-g080-m1` (1-step phantom) | `68.454` | `+18.359` | `2,729.2` | `3.31x` | `0.7125` | `0.8757` | **KILL (`> +1.5` PPL)** |

Two important methodological corrections apply to the Dec-10 H200 table above:
1. **Spectral-cap implementation:** The historical Dec-10 H200 run used a 1-step power-iteration heuristic inside `GaugeQuantLinear._apply_spectral_bound`, which can underestimate the largest singular value and leave individual weights above the cap. `GaugeQuantLinear._apply_spectral_bound` now enforces the **exact largest-singular-value cap** (`||W||_2 <= spectral_bound`) via SVD.
2. **Jacobian operator 2-norm vs. legacy $J^\top$ iteration:** The Dec-10 H200 script iterated repeated $J^\top$ multiplications (`Legacy J^T iter` above), which does **not** estimate the operator 2-norm $\|J\|_2$ on a nonnormal Jacobian. `benchmarks/run_phase1_h14a.py` now iterates on $J^\top J$ via JVP/VJP (`estimate_jacobian_operator_2norm`) and returns $\sqrt{\hat{\lambda}_{\max}(J^\top J)}$. Regenerating a sampled local Scale-0 diagnostic (`30` steps, `seed = 42`, exact SVD cap active, `15` JVP/VJP iterations; recorded in `benchmarks/results_phase1_h14a_dec10.json` under `local_scale0_jvp_vjp_diagnostic`) gives $\|J\|_2 = 1.6932$ (`g065-m1`), `1.9758` (`g080-m1`), `2.0046` (`g080-m2`), and `2.0970` (`g080-Unrolled`) even when empirical trajectory step ratios decay (`q = 0.4636–0.5136`). Per-layer capping at `2.5` therefore stabilizes trajectories relative to unguarded `H14a` but does **not** certify global Banach contractivity $\|dT/dz\|_2 < 1$ of the composed attention + SwiGLU step map.

Even with that trajectory stabilization (`58.12`–`68.45` PPL vs `992.62` unigram floor, empirical `q = 0.675`–`0.738`, and `2.29x`–`3.31x` lower peak activation memory), the best implicit arm (`g=0.80, m=2`) trailed explicit unrolled `Hone-Full-BF16` by **`+8.025` PPL (`+16.02%`)**, failing our Scale-2 inclusion gate (`<= +1.5` PPL).

The unrolled control decomposes that `+8.025` PPL gap cleanly into two separate obstructions:
1. **`+3.342` PPL** from restricting the step operator to the damped step-invariant map (`53.437` vs `50.095`), even with exact unrolled backprop;
2. **`+4.683` PPL** from truncating the Neumann series to 2 phantom steps (`58.120` vs `53.437`).

**Decision:** `H14a` is recorded as `FALSIFIED_EVEN_WITH_CONTRACTION` for Scale-2 inclusion and excluded from the Scale-2 training loop. Scale-2 uses explicit bounded-depth refinement (`H3/H4`, `k_max = 4`). Note that Phase 1 ran at `K = 6` rather than the registered `H14` depth `K >= 8`, so the registered `K >= 8` column remains formally untested in `scale2_gate_measurements_dec10.json`.

---

## 2. Phase 2: Braided Scale-2 `Hone-0` (`~131M` LM & `~122.5M` Algorithmic Reasoning)

Scale-2 braids the surviving Scale-1 operators into a single end-to-end model (`d_model = 1024`, `n_core_layers = 6` weight-tied refinement blocks, `k_max = 4`, `H1` decoupled associative memory with `M = 2048` slots, `H2/H6` canonical $S^{d-1}$ spherical ternary `1.67 bpw` quantisation with `0-bpw` RoPE key-bias split, `H8` Woodbury causal fast-weight context, `H11` butterfly orthogonal mixing, `H12` delta-sparse refinement, and `H13` proximal projection) trained against:
- **`Baseline-Transformer-Scale2-BF16`**: `12`-layer dense BF16 Transformer (`133.06M` LM / `124.94M` Algo) matched on target FLOPs/tok;
- **`Null-H6-Scale2-EuclideanTernary`**: identical `~131M` braided `Hone-0` architecture and `1.67 bpw` ternary bit-width, stripping only the $S^{d-1}$ spherical gauge (`H2/H6`).

### 2.1 Language Modelling (`WikiText-103` + `FineWeb-Edu` 10BT mix, `117.96M` tokens, `3,600` steps)

Job `ahrazzle/6b1b8df51d2c2e31c0b4f111` (`6,467s` H200 = `$8.98`, `vocab = 8192`, `seq_len = 256`, `40% WT103 / 60% FineWeb-Edu` train mix, held-out eval on both domains separately):

| Arm | Params | Bit-Width | Executed FLOPs/tok ($K_{\text{exec}}$) | Expected ACT Depth $\bar{K}$ (Implied FLOPs) | WT103 PPL | FWEDU PPL | Route Weights `(core / mem / wb)` | Prox Violation |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `Hone-0-Scale2-Braided-Ternary` | `130.65M` | `1.64 bpw` core (`2.06` overall) | `534.3M` (`2.04x`, $K_{\text{exec}}=4$) | `2.25` / `2.24` (`299.7M`) | **`30.8725`** | **`42.8301`** | `0.964 / 0.018 / 0.018` | `0.593 -> 5e-8` |
| `Baseline-Transformer-Scale2-BF16` | `133.06M` | `16 bpw` BF16 (`249.0 MiB`) | `261.9M` (`1.00x`, `12` layers) | `12.00` (`261.9M`) | `24.0593` | `34.2218` | dense | — |
| `Null-H6-Scale2-EuclideanTernary` | `130.62M` | `1.64 bpw` Euclidean ternary | `534.3M` (`2.04x`, $K_{\text{exec}}=4$) | `2.02` / `1.98` (`267.4M`) | `36.6358` | `49.7896` | `0.011 / 0.982 / 0.008` | `0.075 -> 5e-8` |

Two things stand out immediately in the LM table:
1. **The spherical gauge (`H2/H6`) scales cleanly from `19.7M` to `131M` at matched executed FLOPs (`534.3M` vs `534.3M`), and the router telemetry explains why.** Stripping $S^{d-1}$ gauge-fixing degrades WT103 PPL by `+5.763` (`30.873` vs `36.636`, a **`15.73%`** relative PPL reduction for `Hone-0`) and FineWeb-Edu PPL by `+6.960` (`42.830` vs `49.790`, **`13.98%`** relative reduction). Without the spherical gauge, the router in `Null-H6` effectively abandoned the noisy Euclidean ternary core (`core = 0.011`) and dumped `98.2%` of its weight into the static memory path, whereas `Hone-0` kept `96.4%`–`97.3%` active core routing.
2. **Honest gap vs dense BF16 on LM (and non-matched executed compute):** Because batched training and `early_exit_eval=False` validation run all `k_max = 4` refinement steps, both `Hone-0` and `Null-H6` executed **`534.3M` non-embedding FLOPs/tok (`2.04x` Baseline's `261.9M`)**, while ACT's expected depth was `2.25`/`2.24` (`299.7M` implied expected-depth FLOPs). At `1.64 bpw` ternary (`32.08 MiB` full binary = **`7.76x` smaller** than `249.0 MiB` BF16 dense), `Hone-0` still sits `+28.32%` behind the `16 bpw` BF16 dense Transformer on WT103 (`+25.15%` on FineWeb-Edu) despite executing `2.04x` as many batched FLOPs/tok. Batched `early_exit_eval=True` matched full unrolled eval to four decimal places (`30.8726` vs `30.8725` WT103; `42.8299` vs `42.8301` FWEDU), though batched early exit only skips a step once every token in the batch halts. Closing that LM PPL gap likely needs a `2.1–2.6 bpw` spherical quantiser (`H2` registered regime) or longer QAT scheduling; ternary `1.64 bpw` alone does not match BF16 dense LM perplexity yet.

### 2.2 Long-Range Multi-Hop Algorithmic Reasoning (`L = 256`, `2,000` steps)

Job `ahrazzle/6b1b8df51d2c2e31c0b4f113` (`2,075s` H200 = `$2.88`, `vocab = 256`, `seq_len = 256`, binomial SEs shown alongside exact `n`):

| Arm | Params | Executed FLOPs/tok ($K_{\text{exec}}$) | Expected ACT $\bar{K}$ (Implied FLOPs) | Overall (`n=1536`) | Val CE | `B1_easy` (`n=264`) | `B1_hard` (`n=264`) | `B2_assoc_L256` (`n=264`) | `B2_3hop_L256` (`n=264`) | `B3_kb512` (`n=480`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Hone-0-Scale2-Braided-Ternary` | `122.53M` | `534.3M` (`2.04x`, $K_{\text{exec}}=4$) | `2.03` (`270.8M`) | **`52.02% +/- 1.27pp`** | **`1.5428`** | **`85.98% +/- 2.14pp`** ($\bar{K}=1.17$) | `5.68% +/- 1.42pp` ($\bar{K}=1.10$) | **`24.62% +/- 2.65pp`** ($\bar{K}=2.09$) | `4.55% +/- 1.28pp` ($\bar{K}=3.94$) | `100.0%` ($\bar{K}=1.84$) |
| `Baseline-Transformer-Scale2-BF16` | `124.94M` | `261.9M` (`1.00x`, `12` layers) | `12.00` (`261.9M`) | `47.53% +/- 1.27pp` | `1.7894` | `69.32% +/- 2.84pp` | `5.68% +/- 1.42pp` | `16.29% +/- 2.27pp` | `3.41% +/- 1.12pp` | `100.0%` |
| `Null-H6-Scale2-EuclideanTernary` | `122.49M` | `534.3M` (`2.04x`, $K_{\text{exec}}=4$) | `1.98` (`265.1M`) | `39.58% +/- 1.25pp` | `2.0437` | `33.33% +/- 2.90pp` | `7.20% +/- 1.59pp` | `4.92% +/- 1.33pp` | `3.03% +/- 1.05pp` | `100.0%` |

On algorithmic reasoning at `L = 256`, the spherical gauge adds **`+12.44 pp`** overall against the iso-executed-FLOP Euclidean-ternary null (`Null-H6`, `534.3M` vs `534.3M` executed FLOPs/tok: `5.00x` on `B2_assoc_L256` and `2.58x` on `B1_easy`). Against the `16 bpw` BF16 dense Transformer, braided `1.64 bpw` `Hone-0` scores **`+4.49 pp`** higher overall (`52.02%` vs `47.53%`, `-0.2465` nats val CE; `+16.66 pp` on `B1_easy`, `+8.33 pp` on `B2_assoc_L256`), **but this comparison is NOT compute-matched**: batched training and `early_exit_eval=False` evaluation executed all `k_max = 4` steps (`534.3M` FLOPs/tok = `2.04x` Baseline's `261.9M`; `958.3` facts/executed-GFLOP vs Baseline's `1955.1`), whereas `1.03x` (`270.8M`) reflects ACT's expected depth rather than executed compute.

Two additional caveats belong right beside that result:
- Neither `Hone-0` nor the dense BF16 baseline solved the hardest `4–5`-hop tasks (`B1_hard = 5.68%`, `B2_3hop_L256 = 4.55%` vs `3.41%`) within `2,000` steps.
- Adaptive depth behaved unevenly across task families: `Hone-0` spent `3.94` steps on `B2_3hop_L256` vs `2.09` on `B2_assoc_L256` and `1.17` on `B1_easy`, but dropped to `1.10` steps on `B1_hard` (where it had not yet escaped the chance basin), yielding a slightly negative `B1_hard - B1_easy` delta (`-0.074`).

**`H8` Woodbury exactness verification (`d_k = 128`, `L in {16, 64, 128, 256, 512}`):** incremental rank-1 Woodbury updates matched closed-form ridge inversion to **`max_abs_err <= 1.549e-14`** across all lengths while holding state constant at **`32,768 B`** (`8.0x` smaller than the `262,144 B` KV cache at `L = 512`), with exact `0.0` divergence on unload. Registered `T >= 8192` recall against a matched-byte KV-eviction null remains for multi-seed Scale-2 testing.

### 2.3 `H7 + H14b` Wishart-Orthogonal Micro-Plasticity (`12` Core Projections, `rank = 8`, `<= 512 KiB`)

We ran `H7+H14b` on both Scale-2 domains (`12` adapted projections: `attn.wo` and `ffn.w_down` across all `6` core blocks) and report **all three runs** honestly, including the initial overfit LM schedule that revealed the need for sub-epoch calibration:

1. **Algo `L = 256` (`a_rel = 0.05`, `120` steps, `lr = 1.5e-3`, job `6b1b8df51d2c2e31c0b4f113`):**
   - `wishart_orth` (`308.69 KiB`, `verified = True`, tamper-rejected): Skill-B `4.49% -> 62.79%` (`+58.30 pp`, beating unconstrained `random_lora` `+46.68 pp` and `a0_collapse` `+41.51 pp`; `random_lora_null` `+0.30 pp`), **`10.10x` spectral leakage cut** (`0.005045` vs `0.050954`), **`3.37x` anchor CE drift cut** (`0.5393` vs `1.8168`), and `2.20x` anchor accuracy-drop cut (`-17.28 pp` vs `-38.09 pp`). However, retaining `34.38% / 51.66% = 66.55%` of base accuracy triggers the strict `< 95%` §3 kill threshold at this aggressive learning rate — flagged transparently in `scale2_gate_measurements_dec10.json`.
2. **LM Uncalibrated (`a_rel = 0.05`, `220` steps = `3.44` epochs, `lr = 1.5e-3`, job `6b1b8df51d2c2e31c0b4f111`):**
   - `wishart_orth` (`309.63 KiB`) cut WT103 anchor forgetting `3.75x` PPL / `3.49x` CE (`+1.853` vs `+6.955` PPL) and `1.93x` leakage (`0.0659` vs `0.1269`), while `a0_collapse` collapsed to `0.0` effective plastic rank. However, `3.44` epochs at `lr = 1.5e-3` overfit the `1M`-token STEM Skill-B split on *both* `wishart_orth` (`-1.97` PPL) and `random_lora` (`-4.13` PPL).
3. **LM Calibrated on Exact Reloaded `1.67 bpw` `.hsram` (`a_rel = 0.004`, `80` steps = `0.625` epoch, `bs = 32`, cosine `4e-4 -> 4e-5`, job `ahrazzle/6b1ba2b61d2c2e31c0b566ae`, `218s` H200 = `$0.30`):**
   Reloading `hone_scale2_167bpw.hsram` directly into PyTorch reproduced WT103 PPL to `0.0006` (`30.8731` vs `30.8725`, `reload_int8emb_max_abs_err = 0.001744`).

| Arm (Calibrated LM on `.hsram`) | Anchor WT103 Drift (PPL / CE) | STEM Skill-B Lift (PPL) | Mean / Max Leakage | Eff. Rank | Patch Size | Verified (`<= 0.15`) |
|---|---:|---:|---:|---:|---:|:---:|
| **`wishart_orth`** | **`+0.0008` / `+2e-5`** (`99.997%` ret.) | **`+0.0712`** (`45.339 -> 45.267`) | **`0.0626` / `0.1020`** | `20.5` | **`301.93 KiB`** | **PASS** |
| `random_lora` (unconstrained) | `+0.6565` / `+0.02104` | `+0.2203` (`45.339 -> 45.118`) | `0.1486` / `0.1726` | `1,760.0` | `300.58 KiB` | FAIL (`> 0.15`) |
| `a0_collapse` (`a = 0` null) | `0.0000` / `0.00000` | `0.0000` (total collapse) | `0.0000` / `0.0000` | `0.0` | `1.52 KiB` | trivial zero |
| `random_lora_null` (untrained) | `+0.3734` / `+0.01202` | `-0.5319` (regression) | `0.1321` / `0.1610` | `1,760.0` | `304.26 KiB` | FAIL (`> 0.15`) |

Two structural insights emerge from comparing the Algo and LM `H7` runs:
- **Anchor preservation vs target-gain trade-off:** Calibrating to `< 1` epoch and `a_rel = 0.004` delivered **`820.6x` smaller anchor PPL drift** (`1,052x` smaller CE drift) than unconstrained LoRA (`+0.0008` vs `+0.6565` PPL), cleanly beat `a0_collapse` (`0.0` rank) and `random_lora_null` (`-0.532` PPL regression), and passed the `<= 0.15` spectral-leakage certificate, at `32.3%` of unconstrained LoRA's Skill-B lift (`+0.0712` vs `+0.2203`). Pushing past `90%` of unconstrained LoRA lift without giving up `>= 98%` anchor retention on full-rank LM activations remains an open tuning problem — because LM activations have a broad spectrum (`mean_effective_plastic_rank = 20.5` at `a_rel = 0.004`, giving `2.37x` leakage cut vs `10.10x` on low-rank Algo activations where `mean_effective_plastic_rank = 1,172`).
- **Control gap to close in multi-seed runs:** `benchmarks/train_scale2.py` ran untrained `random_lora_null` rather than a trained random-orthogonal projector (`random_orth_matched`, added in PR `#4`'s `benchmarks/train_ablation.py`); the next multi-seed Scale-2 pass should add `random_orth_matched` and multi-patch (`4`-skill) composition.

---

## 3. Phase 3: Real End-to-End Local CPU SRAM Execution (`< 300 MiB` Local RAM)

We downloaded only the compact packed binary (`hone_scale2_167bpw.hsram`) and calibrated patch (`hone_scale2_skillb_cal.wpatch`) into a local staging directory outside the repository (`WEIGHTS=0` in git) and ran `benchmarks/bench_scale2_local_sram.py` with **`pytorch_imported = False`** (pure NumPy + C11 `hone/csrc/hone_sram_lut.c` compiled with `gcc -O3 -march=native -shared -fPIC -std=c11 -Wall -Wextra -Werror`, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) on an **11th Gen Intel Core i9-11900H (`24 MiB` L3 cache)**.

### 3.1 Whole-Model Footprint vs 3-Block Bank Footprint

| Artifact / Scope | Weights | Packed Footprint | Realized Bit-Width | Compression vs BF16 / FP32 |
|---|---:|---:|---:|---:|
| **Whole trained Scale-2 `Hone-0`** (`hone_scale2_167bpw.hsram`) | `130.65M` total | **`32.081 MiB`** | **`2.0614 bpw` overall** | **`7.76x`** (`249.0 MiB`) / **`15.52x`** (`498.0 MiB`) |
| — Ternary core + memory + Woodbury (`5`-trit base-3 LUT) | `122.16M` | **`23.821 MiB`** (fits `24 MiB` L3) | **`1.6358 bpw`** | `9.78x` / `19.56x` |
| — Per-row INT8 token embeddings + aux FP32 buffers | `8.39M` + aux | `8.031 MiB` + `0.229 MiB` | `8.03 bpw` emb | `2.0x` / `4.0x` |
| **3-block core bank subset** (`21` matrices, `bench_scale2_local_sram.py`) | `30.87M` | **`5.992 MiB`** Ternary5 | `1.63 bpw` | `9.83x` vs BF16 (`58.88 MiB`) / `19.65x` vs FP32 (`117.75 MiB`) |

### 3.2 Numerical Parity, Single-Token CPU Decode, Bank Speedup, and Live Wishart Hot-Swap

- **Numerical parity (`10` probed layers + 4-token e2e decode vs GPU reference):**
  - Max single-layer C11 matvec error: **`1.073e-06`** (`<= 1e-4` gate clear).
  - End-to-end C11 vs PyTorch-with-INT8-emb max logit error: **`0.005427`**; vs FP32-emb: `0.05553` max / `0.00875` mean; **`top1_token_agreement = 1.0000`**; **`logit_cosine_similarity = 0.999984`**.
- **Real single-threaded autoregressive decode (6-token warmup + 16 tokens, full `130.65M` model):**
  - Full depth (`4.000` steps): **`30.31 tok/s`** (`33.00 ms/tok`).
  - Historical Dec-10 early-exit measurement (`3.375` mean steps): `35.07 tok/s` (`28.51 ms/tok`, `1.157x` vs full depth). *Correction:* the Dec-10 early-exit path skipped deeper KV and Woodbury updates for early-exited tokens; `HoneCpuSramRuntime.decode_token(..., early_exit=True)` now lazily backfills deeper KV cache and Woodbury state from each early-exited token's frozen state whenever a later token runs deeper, restoring `< 1e-4` parity with PyTorch `early_exit_eval=True` (early-exit throughput with lazy backfill has not yet been re-timed on the `131M` binary).
- **3-block (`21` trained Scale-2 matrices, `30.87M` weights) bank comparison on identical dequantised weights (all checksums `-5.481`, BF16 `-5.44`):**

| Format (Single Thread, Identical Dequantised Trained Weights) | Bank Size | DRAM Cut | ms / pass | Speedup (Ternary5 / Ref) |
|---|---:|---:|---:|---:|
| **C11 Ternary5-LUT (`hone_ternary_5pack_lut_matvec`)** | **`5.992 MiB`** | `1.00x` | **`1.958 ms`** | **`1.00x`** |
| NumPy BLAS FP32 `sgemv` (`mat @ x`) | `117.750 MiB` | `19.65x` | `5.587 ms` | **`2.85x`** |
| Symmetric Per-Row INT8 ref (`q.astype(f32) @ x * s`, NumPy+BLAS) | `29.536 MiB` | `4.93x` | `6.967 ms` | **`3.56x`** |
| C11 FP32 scalar (`hone_fp32_matvec`) | `117.750 MiB` | `19.65x` | `7.731 ms` | **`3.95x`** |
| C11 BF16 scalar (`hone_bf16_matvec`) | `58.875 MiB` | `9.83x` | `12.248 ms` | **`6.25x`** |

  *Caveat:* The INT8 reference above is NumPy dequant-then-BLAS (`q.astype(float32) @ x`), not a native AVX-512 VNNI INT8 kernel (`llama.cpp`). Benchmarking against native VNNI INT8 and measuring hardware RAPL J/tok telemetry remain open for the multi-seed Scale-2 confirmation pass.
- **Live Wishart patch hot-swap (`hone_scale2_skillb_cal.wpatch`, `301.93 KiB <= 512 KiB`, `12` layers):**
  - Mean hot-swap latency across `5` trials: **`6.497 ms`** (`6.282 ms` min — `15.4x` under the `100 ms` target).
  - Active first-token logit shift after swap: `0.004228`; exact bitwise restoration on `clear_wishart_patch()`: **`0.0`**.
  - Tamper rejection: **both** bit-flipped zlib envelopes and valid-recompressed payload mutations (SHA-256 mismatch) rejected cleanly. `HoneCpuSramRuntime` also supports `hone-skill-patch-v2` (canonical receipt + layers SHA-256 + optional HMAC-SHA256 + all-zero patch rejection).
- **Local RAM budget:** `start_rss = 31.60 MiB`, `after_load_rss = 68.41 MiB`, `peak_hwm = 211.89 MiB`, **`rss_delta = 180.29 MiB < 300 MiB`**.

---

## 4. Receipts, Reproducibility, and Exact Compute Ledger

### 4.1 Artifact SHA-256 Receipts

| Artifact | Size | SHA-256 |
|---|---:|---|
| `hone_scale2_167bpw.hsram` (staged locally, `WEIGHTS=0` in git) | `33,639,504 B` (`32.081 MiB`) | `457ae4e378a3f498f470a1fe2105ffe5817772c3c797161cfa2d29138c0b13ad` |
| `parity_ref.npz` (staged locally) | — | `255db0f421c15a0b3dcc15100e785d251e8dd94fd622538621940e6317c3ffad` |
| `hone_scale2_skillb_cal.wpatch` (file / payload SHA-256) | `309,173 B` (`301.93 KiB`) | `d11726b8517537fb4d441870c1d656aa523ace609119a53330c78b33ab687c3c` / `0b2b17acc7bc2f3723b42068d1a158009a816c874184a1e5a3eff4fc5abd137b` |
| Held-out `val_wt103` (`293,221` tok) | — | `9124f9c90dc048b72e3445d414669ad71c1cffcbd849245ff80dd8a5677f8974` |
| Held-out `val_fwedu` (`524,288` tok) | — | `c450d5520c63ade27463b231c3eca6f31578379fad8b7e6c3245212037bf327e` |
| Held-out `skillb_val` (`262,144` tok) | — | `8162ef026693c24929e4015eef7836a1c55c676e93d774957190ef7f8521fd0e` |

### 4.2 HF Jobs H200 Compute Ledger (`$5.00/hr`, `$45.00` Budget Cap)

| Job | HF Job ID | Outcome | H200 Running Secs | Cost (USD) |
|---|---|---|---:|---:|
| Smoke check (failed env test) | `ahrazzle/6b1b88ca1d2c2e31c0b4d44f` | `ERROR` | `4s` | `$0.0056` |
| Phase 1: `H14a-Contractive` (`19.7M` WT103) | `ahrazzle/6b1b890b7e960a4a6336e5f3` | `COMPLETED` | `566s` | `$0.7861` |
| Initial bootstrap fail (`git` absent in image) | `ahrazzle/6b1b8dd11d2c2e31c0b4f068` | `ERROR` | `13s` | `$0.0181` |
| Initial bootstrap fail (`git` absent in image) | `ahrazzle/6b1b8dd27e960a4a633701a4` | `ERROR` | `4s` | `$0.0056` |
| Phase 2B: Scale-2 Algo `L = 256` + `H7` + `H8` | `ahrazzle/6b1b8df51d2c2e31c0b4f113` | `COMPLETED` | `2,075s` | `$2.8819` |
| Phase 2A: Scale-2 LM (`130.7M`) + `.hsram` export + `H7` | `ahrazzle/6b1b8df51d2c2e31c0b4f111` | `COMPLETED` | `6,467s` | `$8.9819` |
| Phase 2C: Calibrated `H7-LM` on reloaded `.hsram` | `ahrazzle/6b1ba2b61d2c2e31c0b566ae` | `COMPLETED` | `218s` | `$0.3028` |
| **Total H200 Running Time / Spend** | — | — | **`9,347s`** (`9,400s` wall) | **`$12.98`** (`$32.02` under cap) |

### 4.3 Provisional Gate Accounting & Open Next Steps

Running `tools/gate_check.py` (from PR `#5`) against `benchmarks/scale2_gate_measurements_dec10.json` yields `RC = 0` with `provisional = true` (`1/3` seeds):
- **`H7`**: `KILL_GATE_MET` (provisional) on the uncalibrated Algo run (`66.55% < 95%` anchor accuracy retention), contrasted against `99.997%` WT103 inverse-PPL retention (`+0.0008` PPL) at `32.3%` unconstrained lift on calibrated LM; trained `random_orth_matched` control still needed at Scale-2.
- **`H6`**: `NOT_TESTED_AS_REGISTERED` — `oracle_max_divergence = 1.073e-06 <= 1e-4` is recorded, while `wallclock_speedup_x_vs_int8` is left absent (`3.56x` vs the NumPy dequantize-then-BLAS proxy and `2.85x` vs BLAS FP32 are kept in notes as exploratory comparisons) until a matched native INT8 baseline, bit-exact integer oracle, and hardware RAPL J/tok telemetry are measured.
- **`H14`**: `NOT_TESTED_AS_REGISTERED` — Phase 1 ran at `K = 6` rather than the registered `K >= 8` depth, so `implicit_adjoint_diverged` and other registered `K >= 8` metrics are left absent (the `K = 6` non-divergence and `+8.025` PPL gap are preserved in notes); 4-patch composition also remains untested.
- **`H2`**, **`H8`**, and remaining hypotheses: `NOT_TESTED_AS_REGISTERED` (registered `2.1–2.6 bpw` arm, `T >= 8192` vs KV-eviction null, and `S >= 3` multi-seed Holm-Bonferroni statistics remain open for the next Scale-2 confirmation wave).
