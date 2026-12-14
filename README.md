# Hone

**An iterative, gauge-canonical, quotient-manifold statistical refinement engine for compact local-device intelligence.**

**Project site:** <https://moissanite-labs.github.io/hone/> (source in [`site/`](site/), deployed by [`.github/workflows/pages.yml`](.github/workflows/pages.yml))

---

## Why This Exists (The 2040 Lens)

From fifteen years ahead, running a 2026 dense autoregressive Transformer on a laptop or phone looks structurally backwards. A single fixed-depth stack streams gigabytes of floating-point weights out of DRAM once per token to juggle four conflicting jobs at once: static fact memorisation, un-quotiented continuous gauge drift, uniform-depth single-pass inference with premature symbol commitment, and $O(T^2)$ / $O(d^2)$ / $O(N^2)$ / $O(L)$ open-loop execution.

Local hardware is bound by memory bandwidth and cache residency, not peak FLOPs. **Hone** tests whether replacing that monolithic stack with a compact, SRAM-resident **contractive refinement engine**—stripped of radial gauge redundancy, paired with sparse addressable memory, structured $O(d \log d)$ orthogonal operators, exact algebraic projections inside the loop, and Wishart-orthogonal local plasticity—can systematically beat iso-parameter and iso-FLOP dense Transformers.

Everything in this repository is governed by **pre-registered falsification**: twenty-three explicit hypotheses (`H1–H23`) organised across six successive strata down to physical and mathematical bedrock, each paired with a matched modern baseline, a mechanism-specific null control, a machine-checked Pure-`Init` Lean `4.36.0` structural invariant, and a pre-committed kill gate. Mechanisms that fail their matched controls are dropped openly; peeling itself stops cleanly at Layer 6, where further questioning hits four hard walls and yields zero new buildable primitives.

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

### Deep Horizon & Physical Bedrock (`Layers 3–6`, `H15–H23`)
Turning the same interrogation recursively onto Layer 2 exposes three deeper engineering layers before colliding with four proved mathematical and physical limits:

- **Layer 3 — Questioning Layer 2 (`H15–H19`):**
  15. **Dynamic-Rank Mixed-Curvature Fibre Bundles (`H15`):** Allocate active rank on demand across $\mathbb{H}^{k_t} \times S^{m_t} \times \mathcal{S}_{\mathrm{symp}}^{2r_t} \times \mathcal{D}_t$ rather than fixed ambient $\mathbb{R}^D$.
  16. **Set-Valued Multi-Modal Refinement (`H16`):** Refine a compact feasible set $\mathcal{U}_k = \{x_k^{(1..m)}\}$ with negative-curvature mode splitting and monotonic uncertainty volume rather than forced single-point collapse.
  17. **Runtime Pareto-Front Conditioning (`H17`):** Condition one compact checkpoint on live resource prices $(\beta_{\mathrm{compute}}, \beta_{\mathrm{bits}}, \beta_{\mathrm{risk}})$ to sweep the entire accuracy–energy–rigour frontier monotonically.
  18. **Closed-Loop Active Experimental Refinement (`H18`):** Emit information-gain verifier/counterfactual probes bisecting surviving hypotheses in $O(\log(1/\varepsilon))$ queries vs passive $O(1/\varepsilon^2)$.
  19. **Thermodynamics-Native Analog / Digital Split (`H19`):** Run soft unitary butterfly mixing $T_\theta$ on passive photonic Mach–Zehnder / analog / stochastic substrates, reserving crisp digital logic strictly for exact non-expansive projection $\Pi_{\mathcal{C}}$.
- **Layer 4 — Questioning Layer 3 (`H20–H22`):**
  20. **Stall-Triggered Reflexive Basis Discovery (`H20`):** Trigger bounded Levin search over isometric/quotient basis folds $\phi$ inside the loop whenever contraction stalls ($\|x_{k+1} - x_k\| / \|x_k\| \to 1$).
  21. **Decision-Quotient / Blackwell-Sufficient Compression (`H21`):** Discard sensory nuisance entropy at the boundary and refine only minimal sufficient statistics $S(X)$ for downstream decisions and verifiers.
  22. **Dyadic Co-Evolving Operator / Concept Codebooks (`H22`):** Induce losslessly expandable local macro/concept grammars strictly under an MDL gain gate ($C_{\mathrm{dict}} < m \cdot \Delta_{\mathrm{bits}}$).
- **Layer 5 — Physical Bedrock (`H23` + Four Hard Walls):**
  23. **Landauer-Optimal Reversible Refinement (`H23`):** Bijective unitary mixing erases `0` bits (`0 J` floor); physical dissipation tracks irreversibly collapsed Shannon bits (`J / bit collapsed` vs 2026 `~10^{11}\, k_B T \ln 2`).
  - **Four Hard Bedrock Walls:** (1) *Kolmogorov Uncomputability & Rice's Theorem* (bounds `H20` to finite Levin search), (2) *Shannon Rate-Distortion & No-Free-Lunch Floor* (bounds `H21` at $R(D)$), (3) *Second Law / Landauer Limit* ($k_B T \ln 2$ per erased bit, bounds `H23`), and (4) *Gödel / Lawvere Self-Reference Wall* (preserves the observer–verifier boundary).
- **Layer 6 — Exact Diminishing-Returns Stop Sign (`0` Primitives):** Peeling stops cleanly at Layer 6—questioning the four walls yields tautology or unfalsifiable metaphysics with zero buildable primitives (marginal yield across Layers 1–6: `7 → 7 → 5 → 3 → 1 → 0`, total `23`).

---

## Machine-Checked Formal Core (`lean/HoneCore/`)

Before launching neural training runs, the exact algebraic and geometric invariants behind all twenty-three hypotheses (`H1–H23`) and the Layer-6 Stop Sign are formally proved in **Pure-`Init` Lean `4.36.0`** (zero Mathlib, zero `sorry`, `-DwarningAsError=true`, **literal `[]` axioms**—no `propext`, no `Classical.choice`, no `Quot.sound`—verified by `VerifyAxioms.lean` and `leanchecker --fresh`).

| Module | Coverage | Theorems (`[]` Axioms) | Highlights |
| :--- | :---: | :---: | :--- |
| [`lean/HoneCore/GaugeInvariance.lean`](lean/HoneCore/GaugeInvariance.lean) | `H2` | `14` | 2D/4D radial cosine invariance; exact linear-RoPE key-bias & logit split; $SO(2)$ norm/dot invariance. |
| [`lean/HoneCore/ContractiveRefinement.lean`](lean/HoneCore/ContractiveRefinement.lean) | `H3`, `H5` | `11` | Geometric contraction induction; strict residual descent; Banach halting envelope; exact unit-mean conservation & upper bound for $w_{it} = 1 + p_{it} - \bar{p}_i$. |
| [`lean/HoneCore/WishartPullback.lean`](lean/HoneCore/WishartPullback.lean) | `H7` | `9` | Strict positive-definiteness of $g_a = J^\top J + aI$; rank-1 determinant collapse vs ridge determinant positivity; orthogonal adapter zero-drift & Pythagorean split. |
| [`lean/HoneCore/SphericalQuantization.lean`](lean/HoneCore/SphericalQuantization.lean) | `H2`, `H6` | `9` | Spherical Voronoi max-dot $\iff$ min-error; quadratic un-gauged radial error blow-up; canonical distortion bound; exact multiplier-free ternary MAC equivalence; Lagrange Gram $SO(2)$ invariance. |
| [`lean/HoneCore/Layer2Operators.lean`](lean/HoneCore/Layer2Operators.lean) | `H8–H14` | `25` | Exact Woodbury inverse & unload reversibility (`H8`); Galerkin coarse energy & adjointness (`H9`); quotient empirical-risk orbit invariance (`H10`); rational Cayley & Householder $SO(2)/O(2)$ exactness & involution (`H11`); exact delta-sparse update & zero-work (`H12`); proximal non-expansiveness & composed contraction (`H13`); fixed-point perturbation bound & orthogonal patch additive energy (`H14`). |
| [`lean/HoneCore/BedrockHorizon.lean`](lean/HoneCore/BedrockHorizon.lean) | `H15–H23` + L6 | `35` | Lorentz hyperbolic boost & symplectic 2-form invariance (`H15`); nested feasible-set width contraction & mode-split barycentre (`H16`); primal-dual Pareto monotonicity (`H17`); $2^n$ active bisection contraction (`H18`); cascaded MZI unitary norm & digital non-amplification (`H19`); bidirectional Cayley basis-fold & Wall-1 Levin budget (`H20`); Blackwell risk invariance & post-processing monotonicity (`H21`); dyadic codebook MDL & lossless roundtrip (`H22`); bijective zero-erasure, Landauer positive collapse floor & additivity (`H23`); Layer-6 exact stop predicate (`7+7+5+3+1+0 = 23`). |
| **Total** | **`H1–H23` + L6** | **`103 / 103`** | **Zero `sorry`, literal `[]` axioms, `leanchecker --fresh RC=0`.** |

### Reproduce Formal Verification Locally

```bash
cd lean
LEAN_NUM_THREADS=1 lake build
LEAN_NUM_THREADS=1 lake env lean VerifyAxioms.lean
```

Every line printed by `VerifyAxioms.lean` must read `does not depend on any axioms`.

---

## Repository Map

- [Cayley streaming state](studies/gt_expander_state/README.md) — Exact integer spectral checks, a 26-byte C11 state and a parallel CPU scan. The A8 register distinguishes every two-byte swap, yet other two-byte words already collide.

- [Protected registers and stack overflow](studies/latent_core/README.md) — A three-seed CPU pilot for H1 and H4. The eight-slot model first loses information at depth nine. Adding a protected spill stack recovers every tested answer through depth 64, even with conflicting writes.

- [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) — Sealed scientific pre-registration (`H1–H14`) plus dated Addendum A (`Layers 3–6`, `H15–H23`, Four Hard Bedrock Walls, and Layer-6 Diminishing-Returns Stop Sign), matched controls, mechanism-specific nulls, kill gates, and honest prior-art attribution (`N0`/`N1`/`N2`).
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Mathematical and systems blueprint covering Layers 1–6 operators, SRAM memory layout, C11 SIMD LUT arithmetic, analog/digital unitary split, implicit adjoints, and proof-carrying operator patches.
- [`docs/COMPUTE_ROADMAP.md`](docs/COMPUTE_ROADMAP.md) — Gate-driven scaling plan from Scale-0 formal core through Scale-1 (`15M–30M`) multi-seed ablations, Scale-2 (`125M–350M` `Hone-0`) hardware telemetry, Scale-3 open weights & C11 edge runtime, and Scale-4 deep-horizon probes.
- [`lean/`](lean/) — Zero-axiom Pure-`Init` Lean `4.36.0` formal certificate suite (`HoneCore`, `103/103` theorems).

---

## Status & Licence

- **Scale-0 Formal Core:** Complete (`103/103` literal-`[]`-axiom Lean `4.36.0` theorems verified across `H1–H23` + Layer-6 Stop Sign).
- **Scale-1 / Scale-2 Neural Experiments:** Pre-registered; execution gated on SHA-256 pre-registration sealing and reference engine parity.
- **Licence:** [Apache-2.0](LICENSE).
