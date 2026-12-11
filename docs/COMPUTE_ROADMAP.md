# Hone Compute & Verification Roadmap

Hone follows a **gate-driven scaling discipline**: no mechanism graduates to larger GPU budgets until its exact algebraic invariants compile in Pure-`Init` Lean `4.36.0` (Scale-0) and it beats both an iso-parameter/iso-FLOP dense Transformer baseline and its mechanism-specific null control across multiple seeds at small scale (Scale-1). Compute is allocated selectively to verified survivors rather than spent uniformly on untested composites.

---

## Stage Overview

| Stage | Parameter / Compute Scope | Primary Objective | Exit & Promotion Gate |
| :--- | :--- | :--- | :--- |
| **Scale-0** | CPU-only (`0` GPU hours) | Machine-checked Lean `4.36.0` invariants (`H1–H23` + Layer-6 Stop Sign), exact-$\mathbb{Q}/\mathbb{Z}$ numerical reference oracles, and C11 AVX2/NEON kernel unit verification. | `103/103` literal-`[]`-axiom Lean theorems (`leanchecker --fresh RC=0`) + bit-exact C11-vs-oracle parity (`COMPLETE` for Lean core). |
| **Scale-1** | `15M–30M` active params (`~1B–3B` tokens/run, $S \ge 5$ seeds) | Controlled ablation ladder testing **`H1–H14`** individually against matched baselines & mechanism nulls, followed by pairwise destructive-interference seam audits. | Each surviving mechanism clears its pre-committed `Gate H*` at $p_{\mathrm{Holm}} < 0.05$; failed mechanisms are publicly logged and dropped. |
| **Scale-2** | `125M–350M` active params (`~20B–50B` tokens, $S \ge 3$ seeds) | Full-stack **`Hone-0`** combining only Scale-1 survivors, end-to-end training with `O(1)` implicit adjoints, and live laptop-CPU SRAM latency & energy benchmarking. | Beats iso-param and iso-FLOP dense RMSNorm/RoPE/SwiGLU/GQA Transformer on held-out reasoning, tok/s, active DRAM bytes/tok, and J/tok. |
| **Scale-3** | Open-weight releases + standalone C11 edge runtime | Public weights, zero-dependency C11 AVX2/NEON runtime, reproducible benchmark suite, and peer-to-peer proof-carrying operator patch registry. | Reproducible third-party verification on commodity laptops & edge SoCs with full hardware energy telemetry and open licences. |
| **Scale-4 (Horizon)** | Gated strictly behind Scale-2 survival | Controlled probes of Layers 3–5 (**`H15–H23`**: mixed-curvature bundles, set-valued refinement, Pareto conditioning, active bisection, analog/digital split, reflexive basis fold, Blackwell sufficiency, co-evolving codebooks, reversible bit-erasure telemetry). | Clears `Gate H15–H23` against matched nulls before any bespoke hardware or full-scale integration; peeling stops at Layer 6 (`0` primitives). |

---

## Scale-0: Formal Core and Exact-Arithmetic Oracles (`0` GPU Hours)

**Status:** Lean `4.36.0` formal core complete (`103/103` theorems covering `H1–H23` + Layer-6 Stop Sign, literal `[]` axioms, `leanchecker --fresh RC=0`).

1. **Formal Structural Core (`lean/HoneCore/`):**
   - Certify all Layer-1 (`H1–H7`), Layer-2 (`H8–H14`), and Layers 3–6 (`H15–H23` + Layer-6 Stop Sign) exact algebraic and geometric invariants (`BedrockHorizon.lean` adds 35 literal-`[]`-axiom certificates covering Lorentz hyperbolic boosts, symplectic 2-form preservation, set-valued contraction, primal-dual Pareto comparative statics, $2^n$ active bisection, cascaded MZI unitaries & digital non-amplification, bidirectional Cayley basis folds & Wall-1 Levin budget, Blackwell decision-risk invariance, dyadic codebook MDL/roundtrip, Landauer reversible zero-erasure vs strictly positive collapse energy, and the Layer-6 stop predicate).
2. **Exact-$\mathbb{Z}/\mathbb{Q}$ Reference Harness & C11 Micro-Kernels:**
   - Validate packed ternary/Voronoi AVX2 and NEON LUT kernels bit-for-bit against exact integer arithmetic before touching neural checkpoints.
   - Verify Woodbury rank-$r$ compilation/unloading and Cayley/Householder butterfly sweeps in float64/exact-rational test suites (`max error < 1e-12`).

---

## Scale-1: Controlled `15M–30M` Ablation Ladder (`H1–H14`)

Scale-1 runs on compact models (`d = 384–512`, `15M–30M` active parameters) where five random seeds per arm are cheap enough to resolve real effects without statistical noise.

### Phase 1A — Layer-1 Core Mechanisms (`H1–H7`)
- **Shared Baseline Arm:** Modern dense Transformer (`RMSNorm`, `RoPE`, `SwiGLU`, `GQA`, matched active parameter count and matched FLOPs per token).
- **Controlled Ablation Arms:**
  - `H1`: Decoupled sparse addressable memory $\mathcal{M}$ vs iso-byte dense MLP null.
  - `H2`: Canonical $S^{d-1}$ weight gauge + `0-bpw` RoPE key-bias separation + Poisson-kernel Q/K bias init vs un-gauged Euclidean quantisation null (evaluated at FP16, `2.56 bpw`, `2.09 bpw`, and `1.58-bit` ternary).
  - `H3`: Weight-tied contractive iteration + residual halting vs fixed-depth loop null and unrolled iso-FLOP Transformer.
  - `H4`: Continuous latent refinement buffer ($K \in \{2, 4, 8\}$) + lightweight discrete codec vs single-step codec null and discrete CoT baseline.
  - `H5`: Failure-boundary unit-mean MDL objective ($w_{it} = 1 + p_{it} - \bar{p}_i$) vs flat-CE null and scrambled-weight null.
  - `H6`: Native C11 AVX2/NEON ternary/Voronoi kernel throughput & energy vs INT8/FP16 reference and scalar ternary null.
  - `H7`: Wishart-pullback ($a_{\mathrm{rel}} = 0.05$) orthogonal micro-plasticity adapters vs unconstrained LoRA, un-damped $a = 0$ null, and random-orthogonal null.

### Phase 1B — Layer-2 Asymptotic Mechanisms (`H8–H14`)
- `H8`: Closed-form Woodbury rank-$r$ document compilation ($T \in \{4\text{k}, 8\text{k}, 16\text{k}, 32\text{k}\}$) vs full attention and matched-byte KV-eviction null, plus exact unload reversibility check.
- `H9`: Multigrid V-cycle coarse-to-fine refinement vs causal Transformer and single-scale parallel refinement null on long-range bracket/type/graph invariants.
- `H10`: Data-gauge canonicalised quotient training ($\alpha$-canonical ASTs & algebraic normal forms) vs raw training and data-augmentation null.
- `H11`: $O(d \log d)$ butterfly/Cayley/Householder structured orthogonal refinement core vs dense $O(d^2)$ core and iso-parameter low-rank/pruned null.
- `H12`: Event-driven delta-sparse propagation ($|\Delta x_{k,i}| > \varepsilon$) vs dense loop and random coordinate-masking null.
- `H13`: Alternating neuro-algebraic proximal splitting ($x_{k+1} = \Pi_{\mathcal{C}}(T_\theta(x_k))$) vs unconstrained loop and matched-budget post-hoc tool-retry null.
- `H14`: $O(1)$-memory implicit adjoint training vs unrolled $K$-step BPTT and 1-step truncated BPTT null; multi-skill composition of 4 proof-carrying KB patches vs uncertified patch-sum null.

### Phase 1C — Pairwise Braiding & Destructive-Interference Audit
- Explicitly test the four high-risk couplings (`Quantisation × Contraction`, `Butterfly × Delta-Sparsity`, `Proximal × Implicit Adjoint`, `Woodbury × Wishart Adapters`).
- Freeze the **Scale-2 Survivor Configuration** publicly in a dated pre-registration addendum before launching Scale-2.

---

## Scale-2: Full-Stack `Hone-0` (`125M–350M` Active Parameters) & Local Hardware Audit

Scale-2 composes **strictly the surviving mechanisms** from Scale-1 into a unified local-device engine (`Hone-0`, targeting $\le 32\text{–}96\text{ MiB}$ packed active weights) trained on curated code, mathematical reasoning, formal logic, and general text corpora alongside an iso-parameter and iso-FLOP dense Transformer control trained from scratch on the exact same data stream.

### Hardware & Energy Telemetry Requirements
Every Scale-2 benchmark reports:
1. **Quality:** Held-out perplexity, multi-step symbolic/code pass@1, long-context retrieval, and retained-vs-adapted micro-plasticity Pareto curves.
2. **Systems Efficiency (CPU & Edge):** Single-thread and multi-thread CPU `tok/s`, L2/L3 cache miss rate (`perf stat`), DRAM bytes transferred per token, peak RSS, and per-token iteration histogram $P(K = k)$.
3. **Energy Telemetry:** Hardware power readings (`NVML` on GPU runs; Intel/AMD RAPL or Apple/ARM board power counters on CPU runs) reporting average watts, `J/tok`, `tok/J`, and total run `Wh` with measurement caveats documented explicitly.

---

## Scale-3: Open Weights, Zero-Dependency Edge Runtime, and Patch Ecosystem

Upon clearing Scale-2 gates:
1. **Open-Weight Release:** Publish verified FP16 reference checkpoints, native packed ternary/spherical-Voronoi weights, and SHA-256 manifests under open licences with complete model cards and ablation logs (including negative results).
2. **Standalone C11 Edge Runtime:** Zero-dependency C11 library (`AVX2`, `AVX-512`, `ARM NEON`) supporting adaptive halting ($\tau$ knob), hot-compiled Woodbury document contexts, and proof-carrying operator patch verification/loading in milliseconds.
3. **Proof-Carrying Skill Patch Spec:** Open binary format and verifier CLI allowing local users to train a kilobyte skill patch on-device via $O(1)$ implicit adjoints + Wishart orthogonal projection, attach a deterministic verifier witness, and share it without exchanging base weights or trusting opaque LoRA checkpoints.

---

## Compute Budget Envelope (Grant-Backed Planning Estimate)

| Phase | Target Hardware Class | Estimated Compute Budget | Notes |
| :--- | :--- | :--- | :--- |
| **Scale-0** | Local workstation CPU | `0` GPU hours | Complete for Lean `4.36.0` core (`< 1s` rebuild, `< 400 MiB` RAM). |
| **Scale-1 (1A + 1B + 1C)** | Single-node `1×–8×` H100/H200 or equivalent cloud grant | `~300–600` H100-eq GPU hours | Covers 14 controlled ablations + nulls ($S = 5$ seeds) + seam audits at `15M–30M`. |
| **Scale-2 (`Hone-0` + Dense Control)** | Multi-GPU node (`8×` H100/H200) + local laptop/desktop CPUs | `~1,500–3,000` H100-eq GPU hours | Full `125M–350M` comparison ($S = 3$ seeds) + hardware CPU/energy benchmarks. |
| **Scale-3 (Release & Verification)** | Commodity laptops (`x86_64` AVX2, `ARM64` NEON) | `< 100` GPU hours + local CPU suite | Quantisation verification, C11 SIMD benchmarking, reproducible artefact publication. |

Every phase is independently valuable and publishable: even if half of `H1–H14` are falsified at Scale-1, the resulting open multi-seed null-controlled ablation map and formal Lean core remain directly useful to the compact-model community.
