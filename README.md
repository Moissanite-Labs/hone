# Hone

**An iterative, gauge-canonical, quotient-manifold statistical refinement engine for compact local-device intelligence.**

---

## Why This Exists (The 2040 Lens)

From fifteen years ahead, running a 2026 dense autoregressive Transformer on a laptop or phone looks structurally backwards. A single fixed-depth stack streams gigabytes of floating-point weights out of DRAM once per token to juggle four conflicting jobs at once: static fact memorisation, un-quotiented continuous gauge drift, uniform-depth single-pass inference with premature symbol commitment, and $O(T^2)$ / $O(d^2)$ / $O(N^2)$ / $O(L)$ open-loop execution.

Local hardware is bound by memory bandwidth and cache residency, not peak FLOPs. **Hone** tests whether replacing that monolithic stack with a compact, SRAM-resident **contractive refinement engine**—stripped of radial gauge redundancy, paired with sparse addressable memory, structured $O(d \log d)$ orthogonal operators, exact algebraic projections inside the loop, and Wishart-orthogonal local plasticity—can systematically beat iso-parameter and iso-FLOP dense Transformers.

Everything in this repository is governed by **pre-registered falsification**: fourteen explicit hypotheses (`H1–H14`), each paired with a matched modern Transformer baseline, a mechanism-specific null control, a machine-checked Pure-`Init` Lean `4.36.0` structural invariant, and a pre-committed kill gate. Mechanisms that fail their matched controls are dropped openly.

---

## Architecture at a Glance

```mermaid
flowchart LR
    U["Input u"] --> Q["Data-Gauge Canonicaliser Q(u)"]
    Q --> E["Discrete Codec E_in"]
    E --> Z["Latent Buffer Z^(0) on S^(d-1)"]
    M["Sparse Addressable Memory M"] --> T
    W["Woodbury Fast-Weight Context ΔT_doc"] --> T
    A["Wishart-Orthogonal Skill Patches ΔW_i"] --> T
    subgraph SRAM["SRAM-Resident Refinement Loop (Hone Core)"]
        T["Contractive T_θ (Butterfly/Cayley + Ternary/Voronoi LUT)"] --> D["Delta-Sparse Gate |Δx_k| > ε"]
        D --> P["Neuro-Algebraic Projection Π_C"]
        P --> H{"||x_k - x_(k-1)|| / ||x_(k-1)|| < τ ?"}
        H -- "Iterate (Multigrid V-Cycle)" --> T
    end
    H -- "Converged x*" --> Dec["Discrete Codec D_out"]
    Dec --> Y["Output y"]
```

### Layer 1 — Seven Structural Shifts (`H1–H7`)
1. **Decoupled Addressable Memory (`H1`):** Keep static facts in sparse addressable memory $\mathcal{M}$ so the active refinement core stays inside CPU L2/L3 cache.
2. **Canonical $S^{d-1}$ Gauge & `0-bpw` RoPE Key-Bias (`H2`):** Fix redundant radial scale degrees of freedom onto $S^{d-1}$ and separate $R_t(W_k h_t + b_k) = R_t(W_k h_t) + R_t(b_k)$ prior to low-bit KV quantisation, with Poisson-kernel pre-rotation Q/K bias initialisation.
3. **Adaptive-Depth Contractive Refinement (`H3`):** Iterate a weight-tied contractive operator $T_\theta$ until relative residual $\|x_k - x_{k-1}\|_2 / \|x_{k-1}\|_2 < \tau$, backed by the Banach halting envelope $\|x_n - x^*\| \le \frac{L}{1-L}\|x_n - x_{n-1}\|$.
4. **Continuous Latent Refinement Buffer (`H4`):** Settle multi-step constraints in continuous spherical space before decoding discrete tokens.
5. **Failure-Boundary MDL Objective (`H5`):** Apply unit-mean failure reweighting $w_{it} = 1 + p_{it} - \bar{p}_i$ ($\frac{1}{T}\sum_t w_{it} = 1$) alongside compute and bit-width regularisation.
6. **Native Ternary / Spherical Voronoi SRAM Arithmetic (`H6`):** Execute multiplier-free add/subtract and SIMD LUT kernels ($\sum_i q_i x_i = \sum_{q_i=+1} x_i - \sum_{q_i=-1} x_i$) directly in L1/L2 cache.
7. **Wishart-Pullback Orthogonal Micro-Plasticity (`H7`):** Regularise curvature via $g_a = J^\top J + aI$ ($a > 0$) to cure rank collapse and project local skill adapters onto low-curvature subspaces ($J\Delta w \approx 0$).

### Layer 2 — Seven Asymptotic Ceiling Removals (`H8–H14`)
8. **Algebraic Fast-Weight Compilation (`H8`):** Compile long contexts in one pass via closed-form Woodbury/Wishart rank-$r$ patches $\Delta T_{\mathrm{doc}}$ ($O(1)$ forward vs $O(T^2)$ KV re-reading, zero backprop, exact unload reversibility).
9. **Multigrid Coarse-to-Fine Refinement (`H9`):** Replace $O(N^2)$ left-to-right token generation with V-cycle restriction/prolongation ($A_c = P^\top A P$) for $O(N)$ global constraint propagation.
10. **Data-Gauge Quotient Training (`H10`):** Canonicalise exact equivalence classes ($\alpha$-equivalent ASTs, algebraic normal forms, verifier classes) before loss computation so compact weights never waste capacity on surface symmetry orbits.
11. **Fast Structured Orthogonal Operators (`H11`):** Replace dense $O(d^2)$ blocks inside $T_\theta$ with $O(d \log d)$ butterfly / rational Cayley / Householder factors—exact $O(d)/SO(d)$ orthogonality by construction ($\sim 340\times$ parameter/traffic reduction at $d = 4096$).
12. **Delta-Sparse Event-Driven Refinement (`H12`):** Propagate only active coordinate deltas $|\Delta x_{k,i}| > \varepsilon$ via $M x_k = M x_{k-1} + M \Delta x_k$, costing zero work on settled coordinates.
13. **Alternating Neuro-Algebraic Proximal Splitting (`H13`):** Embed non-expansive exact constraint projections $\Pi_{\mathcal{C}}$ inside the loop ($x_{k+1} = \Pi_{\mathcal{C}}(T_\theta(x_k))$, Douglas–Rachford/ADMM) rather than bolting on fragile external tool calls.
14. **$O(1)$-Memory Implicit Adjoints & Proof-Carrying Patches (`H14`):** Train fixed points $x^* = T_\theta(x^*)$ locally with $O(1)$ depth memory via the Implicit Function Theorem, and exchange kilobyte Wishart-orthogonal skill patches carrying deterministic verifier witnesses.

---

## Machine-Checked Formal Core (`lean/HoneCore/`)

Before launching neural training runs, the exact algebraic and geometric invariants behind all fourteen hypotheses (`H1–H14`) are formally proved in **Pure-`Init` Lean `4.36.0`** (zero Mathlib, zero `sorry`, `-DwarningAsError=true`, **literal `[]` axioms**—no `propext`, no `Classical.choice`, no `Quot.sound`—verified by `VerifyAxioms.lean` and `leanchecker --fresh`).

| Module | Coverage | Theorems (`[]` Axioms) | Highlights |
| :--- | :---: | :---: | :--- |
| [`lean/HoneCore/GaugeInvariance.lean`](lean/HoneCore/GaugeInvariance.lean) | `H2` | `14` | 2D/4D radial cosine invariance; exact linear-RoPE key-bias & logit split; $SO(2)$ norm/dot invariance. |
| [`lean/HoneCore/ContractiveRefinement.lean`](lean/HoneCore/ContractiveRefinement.lean) | `H3`, `H5` | `11` | Geometric contraction induction; strict residual descent; Banach halting envelope; exact unit-mean conservation & upper bound for $w_{it} = 1 + p_{it} - \bar{p}_i$. |
| [`lean/HoneCore/WishartPullback.lean`](lean/HoneCore/WishartPullback.lean) | `H7` | `9` | Strict positive-definiteness of $g_a = J^\top J + aI$; rank-1 determinant collapse vs ridge determinant positivity; orthogonal adapter zero-drift & Pythagorean split. |
| [`lean/HoneCore/SphericalQuantization.lean`](lean/HoneCore/SphericalQuantization.lean) | `H2`, `H6` | `9` | Spherical Voronoi max-dot $\iff$ min-error; quadratic un-gauged radial error blow-up; canonical distortion bound; exact multiplier-free ternary MAC equivalence; Lagrange Gram $SO(2)$ invariance. |
| [`lean/HoneCore/Layer2Operators.lean`](lean/HoneCore/Layer2Operators.lean) | `H8–H14` | `25` | Exact Woodbury inverse & unload reversibility (`H8`); Galerkin coarse energy & adjointness (`H9`); quotient empirical-risk orbit invariance (`H10`); rational Cayley & Householder $SO(2)/O(2)$ exactness & involution (`H11`); exact delta-sparse update & zero-work (`H12`); proximal non-expansiveness & composed contraction (`H13`); fixed-point perturbation bound & orthogonal patch additive energy (`H14`). |
| **Total** | **`H1–H14`** | **`68 / 68`** | **Zero `sorry`, literal `[]` axioms, `leanchecker --fresh RC=0`.** |

### Reproduce Formal Verification Locally

```bash
cd lean
LEAN_NUM_THREADS=1 lake build
LEAN_NUM_THREADS=1 lake env lean VerifyAxioms.lean
```

Every line printed by `VerifyAxioms.lean` must read `does not depend on any axioms`.

---

## Repository Map

- [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) — Sealed scientific pre-registration: the 14 structural bottlenecks, exact equations, falsifiable hypotheses `H1–H14`, matched controls, mechanism-specific nulls, kill gates, and honest prior-art attribution (`N0`/`N1`/`N2`).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Mathematical and systems blueprint covering Layer-1 and Layer-2 operators, SRAM memory layout, C11 SIMD LUT arithmetic, implicit adjoints, and proof-carrying operator patches.
- [`docs/COMPUTE_ROADMAP.md`](docs/COMPUTE_ROADMAP.md) — Gate-driven scaling plan from Scale-0 formal core through Scale-1 (`15M–30M`) multi-seed ablations, Scale-2 (`125M–350M` `Hone-0`) hardware telemetry, and Scale-3 open weights & C11 edge runtime.
- [`lean/`](lean/) — Zero-axiom Pure-`Init` Lean `4.36.0` formal certificate suite (`HoneCore`).

---

## Status & Licence

- **Scale-0 Formal Core:** Complete (`68/68` literal-`[]`-axiom Lean `4.36.0` theorems verified).
- **Scale-1 / Scale-2 Neural Experiments:** Pre-registered; execution gated on SHA-256 pre-registration sealing and reference engine parity.
- **Licence:** [Apache-2.0](LICENSE).
