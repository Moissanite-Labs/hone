# Hone Architecture Blueprint

Hone treats compact local intelligence as a **bandwidth-bound fixed-point refinement problem** rather than a depth-stacked dense matrix pipeline. Every design choice below aims to keep the active refinement operator inside CPU L2/L3 cache (or small edge SRAM), eliminate un-quotiented gauge degrees of freedom before quantisation, and replace $O(T^2)$ / $O(d^2)$ / $O(N^2)$ / $O(L)$ bottlenecks with exact algebraic structures.

---

## 1. End-to-End Execution Topology

```mermaid
flowchart LR
    In["Discrete Input u"] --> Q["Data-Gauge Canonicaliser Q(u)"]
    Q --> Enc["Lightweight Codec E_in"]
    Enc --> Z0["Latent Buffer Z^(0) on S^(d-1)"]
    Mem["Sparse Addressable Memory M"] --> Core
    Doc["Compiled Fast-Weight Patch ΔT_doc (Woodbury)"] --> Core
    Adp["Wishart-Orthogonal Skill Patches ΔW_i"] --> Core
    subgraph Loop["Adaptive Multigrid Refinement Core (SRAM-Resident)"]
        Core["Contractive Operator T_θ (Butterfly/Cayley + Ternary/Voronoi)"] --> Delta["Delta-Sparse Gate |Δx_k| > ε"]
        Delta --> Prox["Neuro-Algebraic Projection Π_C"]
        Prox --> Halt{"||x_k - x_(k-1)|| / ||x_(k-1)|| < τ ?"}
        Halt -- "No (k < K_max)" --> Core
    end
    Halt -- "Yes (Fixed Point x*)" --> Dec["Discrete Output Codec D_out"]
    Dec --> Out["Verified Output y"]
```

```text
+-------------------------------------------------------------------------+
| DRAM / NVMe (Cold, Rarely Streamed)                                     |
|   [ Sparse Addressable Memory M ]  [ Swappable Proof-Carrying Patches ] |
+--------------------+-------------------------------------+--------------+
                     | sparse top-k fetch                  | KB patch load
                     v                                     v
+-------------------------------------------------------------------------+
| L2 / L3 SRAM (Hot, Reused Across K Refinement Iterations)               |
|   T_θ: Butterfly/Cayley O(d log d) + Ternary/Voronoi LUT Weights        |
|   ΔT_doc: Rank-r Woodbury Context Operator (Reversible, O(1) Forward)   |
|   Π_C: Exact Syntax / Type / Algebraic Constraint Projector             |
|   Z^(k): Continuous Latent Refinement Buffer (Multigrid V-Cycle Levels) |
+-------------------------------------------------------------------------+
```

---

## 2. Layer-1 Core Blueprint (Pillars 1–7)

### 2.1 Decoupled Addressable Memory and Compact Refinement Core
A conventional dense model uses the same FFN parameters to recall arbitrary dates, API names, and chemical constants as it uses to compose logical steps. Hone splits state into:

1. **Addressable Memory Bank $\mathcal{M} = \{(k_j, v_j)\}_{j=1}^M$:** Keys $k_j \in S^{d_k-1}$ are indexed in a compact spherical product-quantised or HNSW table stored in DRAM/mmap. Only top-$m$ matched values ($m \ll M$) enter SRAM on a given refinement step via low-bandwidth gather.
2. **SRAM-Resident Refinement Operator $T_\theta$:** A compact, weight-tied transformation whose total working weight set targets $\le 8\text{–}32\text{ MiB}$ at Scale-2 (ternary/2-bit packed), fitting inside modern laptop L3 caches so iterative steps reuse hot weights instead of stalling on DRAM.

### 2.2 Canonical Quotient-Manifold Weights and `0-bpw` Linear-RoPE Key-Bias Gauge
To eliminate scale redundancy before quantisation, every weight row $w_i$ of $T_\theta$ is projected onto the unit hypersphere $S^{d-1}$ via a deterministic canonical gauge map:

$$\hat{w}_i = \frac{w_i}{\|w_i\|_2 + \varepsilon}, \qquad \hat{h} = \frac{h}{\|h\|_2 + \varepsilon}.$$

Because squared cosine similarity is invariant under arbitrary positive scaling of either argument, fixing $\|w_i\|_2 = 1$ collapses the redundant radial fibre $\mathbb{R}_{>0}$ without altering representational capacity while strictly capping coordinatewise quantisation residuals.

Inside rotary attention layers, linear key projections with bias $k_t = R_t(W_k h_t + b_k)$ are split algebraically prior to KV-cache quantisation:

$$k_t = \underbrace{R_t(W_k h_t)}_{\text{quantised to } 2\text{–}2.5\text{ bpw}} + \underbrace{R_t(b_k)}_{\text{stored once, } 0\text{ bpw/token}}.$$

Attention logits decompose cleanly as:

$$\langle R_s q_s, k_t \rangle = \langle R_s q_s, \tilde{k}_t \rangle + \langle R_{s-t} q_s, b_k \rangle,$$

preventing high-magnitude static bias channels from blowing up per-token KV quantisation ranges. Pre-rotation Q/K bias vectors are initialised from a Poisson-kernel phase distribution so rotary heads align smoothly from step zero without forming activation outlier spikes.

### 2.3 Adaptive-Depth Contractive Iteration and Residual Halting
Rather than stepping through $L$ distinct parameter blocks, Hone iterates a damped, spectrally constrained operator:

$$x_{k+1} = \mathrm{Proj}_{S^{d-1}}\!\left((1 - \alpha) x_k + \alpha F_\theta(x_k, c)\right), \qquad \alpha \in (0, 1).$$

Spectral regularisation (and, in Layer 2, explicit orthogonal Cayley/Householder factors with bounded scalar gains $\gamma < 1$) targets empirical Lipschitz contraction $L < 1$. Inference halts at the earliest iteration $K \le K_{\max}$ satisfying:

$$\frac{\|x_K - x_{K-1}\|_2}{\|x_{K-1}\|_2 + \varepsilon} < \tau.$$

The certified Banach halting envelope $\|x_K - x^*\| \le \frac{L}{1-L}\|x_K - x_{K-1}\|$ turns $\tau$ into a calibrated accuracy-vs-latency knob available at runtime on local devices.

### 2.4 Continuous Latent Refinement Buffer and Discrete Token Codec
Hone separates discrete symbolisation from latent computation:
- **Encoder $E_{\mathrm{in}}$:** Maps discrete input tokens (or canonicalised AST chunks) into a compact latent state buffer $Z^{(0)} \in (S^{d-1})^B$.
- **Latent Refinement Trajectory $\{Z^{(k)}\}_{k=0}^K$:** Runs entirely in continuous spherical geometry with zero intermediate discrete argmax/sampling bottlenecks.
- **Decoder $D_{\mathrm{out}}$:** Emits discrete output tokens only after $Z^{(K)}$ meets the halting criterion (or completes the V-cycle in Layer 2).

### 2.5 Failure-Boundary / Surprise-Weighted MDL Objective
Training uses a minimum-description-length objective combining failure-boundary token credit, expected halting compute, and weight bit-cost:

$$\mathcal{L}_{\mathrm{MDL}}(\theta) = \frac{1}{N}\sum_{i=1}^N \sum_{t=1}^T w_{it}\,\ell_{\mathrm{CE}}(x_{it}; \theta) + \beta_{\mathrm{halt}}\mathbb{E}[K] + \beta_{\mathrm{bits}}\mathcal{B}(\theta), \qquad w_{it} = 1 + p_{it} - \bar{p}_i,$$

where $p_{it} \in [0, 1]$ is the bounded failure/surprise indicator (e.g., detached verifier error or normalised cross-entropy rank) and $\bar{p}_i = \frac{1}{T}\sum_t p_{it}$. Because $\frac{1}{T}\sum_t w_{it} = 1$ identically, gradient scale remains invariant across batches, and trivial sequences ($p_{it} \equiv \bar{p}_i$) degenerate cleanly to standard cross-entropy.

### 2.6 Native Low-Bit Spherical Voronoi / Ternary SRAM Arithmetic
On $S^{d-1}$, minimum-distortion spherical Voronoi lookup reduces identically to maximum inner product ($\arg\min_c \|w-c\|_2^2 = \arg\max_c \langle w, c \rangle$). For the extreme ternary regime $q_i \in \{-1, 0, +1\}$ (packed 4 trits per byte or 5 trits per byte via base-3 encoding):

- **Exact Integer Semantics:** $\sum_i q_i x_i = \sum_{q_i = +1} x_i - \sum_{q_i = -1} x_i$ eliminates hardware multipliers completely.
- **C11 SIMD Micro-Kernel (`AVX2` / `NEON`):** Groups 4 consecutive trits into a 4-element precomputed activation table (`16` or `81` entries in L1 registers via `_mm256_shuffle_epi8` / `vqtbl1q_s8`), amortising activation loads across weight tiles and saturating L1/L2 bandwidth instead of FP32 ALU pipelines.

### 2.7 Wishart-Pullback Orthogonal Micro-Plasticity Adapters
To adapt a frozen local model to a user's codebase or domain without eroding general capabilities, Hone estimates the curvature pullback on a small retained calibration set using a strictly positive-definite Wishart ridge ($a_{\mathrm{rel}} \approx 0.05$ relative to $\operatorname{tr}(J^\top J)/d$):

$$g_a = J^\top J + a I, \qquad P_\perp = I - U_r U_r^\top,$$

where $U_r$ spans the top-$r$ high-curvature eigenspace of $g_a$. Parameter updates $\Delta W = P_\perp \Delta W_{\mathrm{raw}}$ lie in the low-curvature orthogonal subspace ($J \Delta W \approx 0$), preserving retained outputs identically in the exact limit while keeping adaptation energy strictly controlled ($E_a(\Delta W) = a \|\Delta W\|_F^2$).

---

## 3. Layer-2 Operator Blueprint (Pillars 8–14)

### 3.1 Algebraic Fast-Weight Compilation (Woodbury Rank-$r$ Document Operator)
When ingesting a long document or repository context of length $T$, instead of caching $O(T)$ KV vectors and paying $O(T^2)$ attention reads on every turn, Hone compiles a low-rank fast-weight patch $\Delta T_{\mathrm{doc}}$ in a single streaming pass with zero gradient steps:

1. Extract normalised key-value pairs $(U, V) \in \mathbb{R}^{d \times r}$ (either exact low-rank sketch or top-$r$ singular components of the document stream).
2. Solve the $r \times r$ ridge system $M = \left(I_r + \frac{1}{a} U^\top U\right)^{-1}$ ($a > 0$, strictly positive definite).
3. Form the reversible compiled operator:
   $$\Delta T_{\mathrm{doc}}(x) = V \left(\frac{1}{a} U^\top x - \frac{1}{a^2} U^\top U M U^\top x\right).$$

Forward evaluation costs $O(d \cdot r)$ independent of document length $T$. Unloading a document drops $\Delta T_{\mathrm{doc}}$ with exact algebraic reversibility and zero residual state drift.

### 3.2 Multigrid / Coarse-to-Fine Renormalisation Refinement
To eliminate $O(N^2)$ left-to-right constraint propagation on long structured outputs (code modules, proofs, tables), the latent buffer is organised as a dyadic hierarchy $Z_0, Z_1, \dots, Z_L$ with block lengths $N, N/2, \dots, N/2^L$:

- **Pre-smoothing:** Run 1–2 steps of local $T_\theta$ on $Z_\ell$.
- **Restriction:** Pool adjacent blocks $Z_{\ell+1} = R_\ell Z_\ell$ (preserving Galerkin energy $\langle P c, A P c \rangle = \langle c, (P^\top A P) c \rangle$).
- **Coarse Solve:** Run full global refinement at the top level $Z_L$ where sequence length is tiny ($O(1)$–$O(\log N)$).
- **Prolongation & Post-smoothing:** Lift coarse corrections $Z_\ell \leftarrow Z_\ell + P_\ell \Delta Z_{\ell+1}$ back down the V-cycle and polish local symbols.

Global constraints propagate across $N$ positions in $O(\log N)$ hierarchy levels and $O(N)$ total work.

### 3.3 Data-Gauge Quotient Training
Before computing loss on structured modalities (source code, symbolic algebra, formal proofs, structured JSON), inputs and targets pass through a deterministic canonicaliser $Q$ that collapses exact semantic symmetries:
- **Code ASTs:** $\alpha$-renaming local variables to canonical De Bruijn / sequential indices, normalising whitespace and commutative import ordering.
- **Algebraic & Formal Expressions:** Canonical term ordering for commutative-associative operations and stripped redundant parentheses.
- **Verification Classes:** Mapping equivalent verified solutions onto canonical witnesses.

Because $Q(g \cdot x) = Q(x)$ for every symmetry $g$ in the equivalence group, the empirical risk $\mathcal{L}_{\mathrm{quot}}$ is strictly invariant along symmetry orbits, concentrating every parameter bit on semantic distinctions.

### 3.4 Fast Structured Orthogonal Butterfly / Givens / Householder / Cayley Blocks
Dense $d \times d$ linear layers inside $T_\theta$ are replaced by a product of $\lceil \log_2 d \rceil$ butterfly stages, each built from disjoint $2 \times 2$ rational Cayley rotations and/or sparse Householder reflections:

$$W_{\mathrm{struct}} = D_{\mathrm{gain}} \prod_{s=1}^{\lceil \log_2 d \rceil} B_s(\theta_s), \qquad B_s^\top B_s = I_d,$$

where each $2\times 2$ block uses the rational Cayley map $(c^2 - s^2, -2cs;\; 2cs, c^2 - s^2) / (c^2 + s^2)$ (strictly in $SO(2)$ without trigonometric transcendental calls) and $D_{\mathrm{gain}}$ is a diagonal contraction envelope ($\|D_{\mathrm{gain}}\|_\infty \le L < 1$).

| Hidden Width $d$ | Dense $d \times d$ Parameters | Butterfly/Cayley $O(d \log_2 d)$ Parameters | Reduction Factor |
| :---: | :---: | :---: | :---: |
| `512` | `262,144` | `4,608` (`9` stages) | `56.9×` |
| `1024` | `1,048,576` | `10,240` (`10` stages) | `102.4×` |
| `4096` | `16,777,216` | `49,152` (`12` stages) | `341.3×` |

Orthogonality holds identically by construction, eliminating spectral norm drift across deep refinement loops while shrinking weight memory traffic by two orders of magnitude.

### 3.5 Delta-Sparse / Event-Driven Predictive Refinement
For each linear block $M$ inside $T_\theta$, the runtime caches the previous activation $y_{k-1} = M x_{k-1}$ and computes the state delta $\Delta x_k = x_k - x_{k-1}$. Coordinates satisfying $|\Delta x_{k,i}| \le \varepsilon_{\mathrm{gate}}$ are zeroed into a sparse index list $\mathcal{I}_k = \{i : |\Delta x_{k,i}| > \varepsilon_{\mathrm{gate}}\}$:

$$y_k = y_{k-1} + \sum_{i \in \mathcal{I}_k} M_{:, i}\, \Delta x_{k,i}.$$

As the contractive loop settles, $|\mathcal{I}_k| \to 0$ geometrically: early steps perform broad global updates, while final steps execute sparse surgical corrections at a fraction of dense cost.

### 3.6 Alternating Neuro-Algebraic Proximal Splitting
For tasks equipped with deterministic invariants $\mathcal{C}$ (e.g., grammar/type automaton masks, unit/conservation linear subspaces, integer arithmetic constraints, proof-state goal checks), Hone interleaves the neural contraction step $T_\theta$ with a non-expansive algebraic projector $\Pi_{\mathcal{C}}$:

$$x_{k+1} = \Pi_{\mathcal{C}}\!\left(T_\theta(x_k, c)\right).$$

When constraints combine multiple convex or discrete sets $\mathcal{C}_1 \cap \mathcal{C}_2$, Douglas–Rachford splitting alternates reflections without stall. Crucially, because $\Pi_{\mathcal{C}}$ is non-expansive and $T_\theta$ is $L$-contractive, the composite loop retains exact geometric convergence while enforcing hard invariants *inside* latent reasoning rather than after decoding fails.

### 3.7 $O(1)$-Memory Implicit Fixed-Point Training and Proof-Carrying Operator Patches
On-device fine-tuning cannot afford $O(K)$ unrolled activation checkpoints. Once the forward loop reaches $x^* = T_\theta(x^*, c)$, Hone computes exact parameter gradients using $O(1)$ depth memory via a fixed-point adjoint iteration:

$$v_{m+1} = \left(\frac{\partial T_\theta}{\partial x}\Big|_{x^*}\right)^\top v_m + \frac{\partial \mathcal{L}}{\partial x^*}, \qquad \frac{d\mathcal{L}}{d\theta} = \left(\frac{\partial T_\theta}{\partial \theta}\Big|_{x^*}\right)^\top v^*.$$

Because $\|J_{T_\theta}(x^*)\| \le L < 1$, the adjoint iteration converges at the same geometric rate $L$ as the forward loop, using constant RAM regardless of inference depth $K$.

Completed local adaptations export as **Proof-Carrying Operator Patches**—compact kilobyte bundles containing:
1. **Canonical Basis Tag:** Exact hash of the shared $S^{d-1}$ quotient base model.
2. **Low-Rank Orthogonal Delta $\Delta W$:** Quantised adapter parameters projected onto the Wishart-orthogonal complement ($J \Delta W \approx 0$).
3. **Non-Interference & Verifier Witness:** Machine-verifiable orthogonality bound ($\|J \Delta W\|_F / \|\Delta W\|_F \le \epsilon_{\mathrm{orth}}$) plus deterministic verifier pass receipts on target tasks.

Two patches whose subspaces are mutually orthogonal compose additively without retraining or destructive interference, enabling zero-trust peer-to-peer skill sharing across local devices.

---

## 4. Deep Horizon & Physical Bedrock Blueprint (Layers 3–6, `H15–H23`)

Layers 1 and 2 (`P1–P14`) form the immediate Scale-1/Scale-2 engineering contract. Turning the same interrogation recursively onto Layer 2 exposes four deeper strata—ending cleanly at Layer 6 where engineering hits proved physical and mathematical limits.

### 4.1 Layer 3: Geometry, Distributional State, Runtime Frontiers & Physical Substrates (`H15–H19`)

1. **Dynamic-Rank Mixed-Curvature Fibre Bundles (`H15`):** Replace fixed ambient $\mathbb{R}^D$ with an on-demand product bundle $\mathcal{F}_t = \mathbb{H}^{k_t} \times S^{m_t} \times \mathcal{S}_{\mathrm{symp}}^{2r_t} \times \mathcal{D}_t$ ($d_{\mathrm{active}}(t) \le D$), matching hyperbolic boosts to tree hierarchies, $S^{m_t}$ Cayley rotations to angular/quotient features, and symplectic area-preserving updates to conservative trajectories.
2. **Set-Valued Multi-Modal Refinement (`H16`):** Carry a compact feasible ensemble $\mathcal{U}_k = \{x_k^{(1)}, \dots, x_k^{(m)}\}$ rather than forcing premature point collapse. Negative-curvature instability splits modes while conserving barycentre, and incoming constraints contract geometric uncertainty volume monotonically ($\mathcal{U}_{k+1} \subseteq \mathcal{U}_k \implies \operatorname{Vol}(\mathcal{U}_{k+1}) \le \operatorname{Vol}(\mathcal{U}_k)$).
3. **Runtime Pareto-Front Conditioning (`H17`):** Condition $T_\theta$ on live primal-dual prices $(\beta_{\mathrm{compute}}, \beta_{\mathrm{bits}}, \beta_{\mathrm{risk}})$ so one compact checkpoint sweeps the full accuracy–energy–rigour frontier with guaranteed monotone comparative statics ($\beta'_i > \beta_i \implies C_i^*(\beta') \le C_i^*(\beta)$).
4. **Closed-Loop Active Experimental Refinement (`H18`):** When $\operatorname{Vol}(\mathcal{U}_k)$ stays above threshold, emit an information-gain probe (verifier query, unit test, symbolic substitution) bisecting the surviving feasible set ($2^n \operatorname{Vol}(\mathcal{U}_n) \le \operatorname{Vol}(\mathcal{U}_0)$), replacing passive $O(1/\varepsilon^2)$ sampling with $O(\log(1/\varepsilon))$ active queries.
5. **Thermodynamics-Native Analog / Digital Split (`H19`):** Split execution along the exact boundary already created by `H11` and `H13`:

```text
  Analog / Photonic MZI / Stochastic Substrate           Crisp Digital CMOS Logic
+----------------------------------------------+      +------------------------------+
| Soft Unitary Butterfly Mixing T_θ (H11)      |      | Exact Constraint Projector   |
|  - Cascaded 2x2 unitary interferometers      | ---> |   Π_C (syntax/types/algebra) |
|  - Zero digital multipliers; norm-conserving | <--- |  - Non-expansive error cap:  |
|  - Reversible, low-dissipation state flow    |      |    ||Π_C(x+e)-Π_C(x)||<=||e|||
+----------------------------------------------+      +------------------------------+
```

### 4.2 Layer 4: Reflexive Basis, Blackwell Sufficiency & Co-Evolving Codebooks (`H20–H22`)

1. **Stall-Triggered Reflexive Basis Discovery (`H20`):** When contraction ratio $\rho_k = \|x_{k+1} - x_k\| / \|x_k\| \to 1$, trigger a bounded Levin-ordered search over isometric/quotient basis folds $\phi \in \Phi_B$ inside the loop, restoring convergence without breaking Banach guarantees or violating uncomputability.
2. **Decision-Quotient / Blackwell-Sufficient Compression (`H21`):** Discard sensory nuisance entropy at the boundary by compressing $X \mapsto S(X)$ strictly sufficient for downstream decision/verifier risk ($\ell(x, a) = \tilde{\ell}(S(x), a)$), avoiding wasted refinement bandwidth on irrelevant surface reconstruction.
3. **Dyadic Co-Evolving Operator / Concept Codebooks (`H22`):** Incrementally promote local recurring structures into macro symbols strictly under an MDL gate ($C_{\mathrm{dict}} < m \cdot \Delta_{\mathrm{bits}}$) with exact lossless roundtrip expandability ($\mathrm{expand}(\mathrm{compress}(x)) = x$).

### 4.3 Layer 5: Landauer-Optimal Reversible Refinement (`H23`) & Four Bedrock Walls

Bijective unitary mixing stages erase `0` bits and carry a `0 J` Landauer floor; physical dissipation ($E \ge (k_B T \ln 2) \sum_k b_{\mathrm{collapsed}, k}$) occurs strictly at irreversible uncertainty-collapse events (`H16`, `H13`, halting). Hone measures physical efficiency in **`J / bit collapsed`** rather than raw FLOP/W on redundant irreversible work.

Further peeling collides with four proved walls:
1. **Kolmogorov Uncomputability & Rice's Theorem** → bounds `H20` to finite Levin search.
2. **Shannon Rate-Distortion & No-Free-Lunch Floor** → bounds `H21` at $R(D)$.
3. **Second Law of Thermodynamics / Landauer Limit ($k_B T \ln 2$)** → bounds `H23`.
4. **Gödel / Lawvere Self-Reference Wall** → preserves an external verifier/world cut.

### 4.4 Layer 6: Diminishing-Returns Stop Sign

| Layer | Hypotheses | New Buildable Primitives | Limit Encountered | Status |
| :---: | :---: | :---: | :--- | :--- |
| **1** | `H1–H7` | `7` | Bandwidth, radial gauge, uniform depth | Scale-1/2 Core |
| **2** | `H8–H14` | `7` | $O(T^2), O(N^2), O(d^2), O(L)$, open-loop tools | Scale-1/2 Core |
| **3** | `H15–H19` | `5` | Fixed curvature, point state, passive I/O, CMOS | Horizon (Scale-3/4) |
| **4** | `H20–H22` | `3` | Basis stall, nuisance entropy, static codec | Horizon (Scale-4) |
| **5** | `H23` + 4 Walls | `1` | Landauer, Rice/Kolmogorov, Shannon $R(D)$, Gödel/Lawvere | Physical Floor |
| **6** | `None` | `0` | Tautology / unfalsifiable metaphysics | **STOP** |

---

## 5. Reference Verification & Code Layout

- `lean/HoneCore/`: Pure-`Init` Lean `4.36.0` structural proofs covering all 23 hypotheses (`H1–H23`) plus the Layer-6 Stop Sign (`103/103` theorems, literal `[]` axioms, `leanchecker --fresh RC=0`).
- `docs/PREREGISTRATION.md`: Sealed falsifiable hypotheses `H1–H14` + dated Addendum A (`H15–H23`, 4 Bedrock Walls, Layer-6 Stop Sign), matched controls, null baselines, and pre-committed kill gates.
- `docs/COMPUTE_ROADMAP.md`: Phased execution plan from Scale-0 formal verification through Scale-3 open weights and Scale-4 deep-horizon probes.
- Engine reference implementation, ablation harnesses, and C11 SIMD kernels are developed in paired pull requests tested directly against this specification.
