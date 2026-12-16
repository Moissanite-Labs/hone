# Hone: Pre-Registration of an Iterative, Gauge-Canonical, Quotient-Manifold Statistical Refinement Engine

**Program:** `Moissanite-Labs/hone`  
**Status:** Pre-registered prior to Scale-1/Scale-2 neural training runs (Scale-0 formal Lean `4.36.0` structural core verified)  
**Epistemic Tag:** Architectural synthesis and falsifiable experimental specification (`N0` on known primitives; `N1` on verified component anchors; `N2` candidate reserved strictly for verified multi-pillar composition after Scale-1/Scale-2 ablation completion)

---

## 1. The 2040 Diagnosis: Why 2026 Dense Autoregressive Models Are Structurally Mis-Scaled for Local Devices

Look back at 2026 local language models from fifteen years ahead and the dominant architectural failure is not lack of data or insufficient parameter counts. It is that a single dense, un-gauged, fixed-depth autoregressive stack is forced to perform four mathematically incompatible jobs inside the same DRAM-bound matrix multiplies:

1. **Static world-fact memorisation** mixed inextricably into the same dense weights that execute algorithmic reasoning and syntax.
2. **Un-quotiented continuous gauge drift**, where arbitrary radial rescalings, rotational frames, and key-bias shifts burn quantisation bit-width on redundant coordinates that leave the underlying prediction map invariant.
3. **Uniform single-pass computation**, spending the same fixed depth and memory bandwidth on a deterministic closing parenthesis as on a non-trivial algebraic deduction, while committing irrevocably to discrete surface tokens before latent constraints settle.
4. **Dense, unstructured, open-loop execution**, paying $O(T^2)$ KV-cache re-reading, $O(d^2)$ dense weight traffic, $O(N^2)$ left-to-right constraint propagation, uniform loss weighting over already-mastered tokens, and $O(L)$ backpropagation memory without exact algebraic constraints or safe local adaptability.

On a local device—laptop CPU, phone SoC, or single workstation GPU—the physical bottleneck is **memory bandwidth and cache residency**, not peak floating-point throughput. Streaming gigabytes of dense weights out of DRAM once per generated token guarantees poor latency, high joules per token, and brittle behaviour under aggressive low-bit quantisation.

**Hone** is a living research program designed to test whether an explicit alternative—an **iterative, gauge-canonical, quotient-manifold statistical refinement engine**—can systematically outperform matched dense Transformers at identical parameter counts and identical FLOP budgets on compact local hardware. Every architectural mechanism below is paired with a pre-committed null control, a falsifiable hypothesis (`H1–H14`), a machine-checked Pure-`Init` Lean `4.36.0` structural invariant (zero `sorry`, literal `[]` axioms), and an explicit kill gate. If a mechanism fails its matched control, it is pruned rather than rescued by post-hoc tuning.

---

## 2. Fourteen Structural Bottlenecks and Exact Operator Formulations

Hone organises its architecture into two coupled layers: **Layer 1 (`P1–P7`)** replaces the monolithic dense Transformer backbone with a canonical, contractive, SRAM-friendly refinement core; **Layer 2 (`P8–P14`)** removes the remaining asymptotic ceilings in memory access, sequence scaling, symmetry redundancy, structured linear algebra, event-driven sparsity, symbolic constraint enforcement, and local on-device learning.

### Layer 1: Compact Refinement Core (`P1–P7`)

#### P1. Decoupled Addressable Memory vs Compact Refinement Calculus
Rather than burying encyclopaedic lookup tables inside dense MLP matrices, Hone separates an indexed, read-only or hot-swappable addressable memory bank $\mathcal{M} = \{(k_j, v_j)\}_{j=1}^M$ (fetched sparsely via compact geometric keys) from a small, SRAM-resident refinement operator $T_\theta$:

$$x_{k+1} = T_\theta\!\left(x_k,\; \mathcal{R}(x_k, \mathcal{M})\right), \qquad |\theta| \ll |\mathcal{M}|.$$

The refinement weights $\theta$ store *how to reconcile and transform representations*; $\mathcal{M}$ stores *long-tail static facts*.

#### P2. Canonical Quotient-Manifold / Gauge-Fixed Spherical Weights and `0-bpw` RoPE Key-Bias Gauge
In RMSNorm/LayerNorm networks, scaling a weight row $w \mapsto \lambda w$ ($\lambda > 0$) leaves cosine-normalised geometry invariant while linearly inflating un-gauged quantisation error. Hone fixes the radial gauge directly onto the unit hypersphere $S^{d-1}$:

$$\hat{w}_i = \frac{w_i}{\|w_i\|_2 + \varepsilon} \in S^{d-1}, \qquad \frac{\langle \lambda u, v \rangle^2}{\|\lambda u\|_2^2 \|v\|_2^2} = \frac{\langle u, v \rangle^2}{\|u\|_2^2 \|v\|_2^2}.$$

Inside rotary attention, linear-RoPE key biases admit an exact algebraic gauge separation before low-bit KV quantisation:

$$R_t(W_k h_t + b_k) = R_t(W_k h_t) + R_t(b_k), \qquad \langle R_s q_s,\; R_t(W_k h_t + b_k) \rangle = \langle R_s q_s,\; R_t(W_k h_t) \rangle + \langle R_{s-t} q_s,\; b_k \rangle.$$

The bias term $b_k$ is stored once at full precision (`0 bpw` per cached token) and applied analytically outside the low-bit KV quantiser, paired with Poisson-kernel pre-rotation Q/K bias initialisation so rotary phase alignment does not require dense outlier channels.

#### P3. Adaptive-Depth Contractive Iterative Refinement with Residual Halting
Instead of executing $L$ distinct heavy layers per token, Hone iterates a weight-tied refinement operator $T_\theta$ with spectral contraction control ($L_{\mathrm{lip}} = p/q < 1$ in rational arithmetic) until the relative state residual falls below a halting tolerance $\tau$:

$$x_{k+1} = T_\theta(x_k, c), \qquad \text{halt at } K = \min\!\left\{k \le K_{\max} :\; \frac{\|x_k - x_{k-1}\|_2}{\|x_{k-1}\|_2 + \varepsilon} < \tau\right\}.$$

Under contraction factor $L \in (0, 1)$, the distance to the fixed point $x^* = T_\theta(x^*, c)$ is rigorously bounded by the Banach halting envelope:

$$\|x_n - x^*\| \le \frac{L}{1 - L} \|x_n - x_{n-1}\|.$$

Easy inputs converge in 1–2 iterations; hard algebraic or multi-constraint inputs spend deeper compute without enlarging memory footprint.

#### P4. Continuous Latent Refinement Buffer Prior to Discrete Token Codec
Standard autoregressive decoding collapses continuous uncertainty into a discrete vocabulary ID at every step, preventing error correction without emitting verbose scratchpad tokens. Hone separates a lightweight discrete codec $(E_{\mathrm{in}}, D_{\mathrm{out}})$ from a continuous latent buffer $Z^{(k)} \in (S^{d-1})^B$:

$$Z^{(0)} = E_{\mathrm{in}}(u), \qquad Z^{(k+1)} = T_\theta(Z^{(k)}, c) \quad (k = 0,\dots,K-1), \qquad \hat{y} = D_{\mathrm{out}}(Z^{(K)}).$$

Discrete symbols are decoded only after the latent trajectory settles.

#### P5. Failure-Boundary / Surprise-Weighted MDL Objective
Uniform cross-entropy allocates equal gradient budget to low-entropy boilerplate tokens and hard decision boundaries. Hone adopts a bounded, unit-mean failure-boundary reweighting over sequence positions $t \in \{1,\dots,T\}$ (with non-negative failure/surprise indicator $p_{it} \in [0, 1]$ and sequence mean $\bar{p}_i = \frac{1}{T}\sum_{t=1}^T p_{it}$):

$$w_{it} = 1 + p_{it} - \bar{p}_i, \qquad \frac{1}{T}\sum_{t=1}^T w_{it} = 1, \qquad w_{it} \in \left[\tfrac{1}{T},\; 2 - \tfrac{1}{T}\right],$$

$$\mathcal{L}_{\mathrm{MDL}}(\theta) = \frac{1}{N}\sum_{i=1}^N \sum_{t=1}^T w_{it}\, \ell_{\mathrm{CE}}(x_{it}; \theta) + \beta_{\mathrm{halt}} \mathbb{E}[K] + \beta_{\mathrm{bits}} \mathcal{B}(\theta).$$

Unit-mean conservation guarantees zero global learning-rate drift, and flat-error sequences ($p_{it} = \bar{p}_i$) recover standard cross-entropy identically.

#### P6. Native Low-Bit Spherical Voronoi / Ternary SRAM-Resident Arithmetic
Because weights live on the gauge-fixed unit sphere $S^{d-1}$ with bounded coordinatewise distortion, Hone targets native sub-2-bit spherical Voronoi codebooks and ternary weights $q_i \in \{-1, 0, +1\}$ executed via multiplier-free add/subtract and LUT micro-kernels in L1/L2 SRAM:

$$\sum_{i=1}^d q_i x_i = \sum_{q_i = +1} x_i - \sum_{q_i = -1} x_i, \qquad \arg\min_{c \in \mathcal{C} \subset S^{d-1}} \|w - c\|_2^2 = \arg\max_{c \in \mathcal{C}} \langle w, c \rangle.$$

On $S^{d-1}$, Euclidean nearest-neighbour quantisation and maximum inner-product codebook lookup coincide identically.

#### P7. Wishart-Pullback Orthogonal Micro-Plasticity Adapters
Local models need rapid specialisation without catastrophic forgetting. For a retained calibration set with Jacobian $J$ (or activation covariance $H = X^\top X$), the un-regularised pullback $J^\top J$ suffers Wishart rank collapse ($\det(u u^\top) = 0$, condition number $\kappa \sim 10^{12}$). Hone uses the Wishart-regularised pullback metric with relative ridge $a > 0$:

$$g_a = J^\top J + a I, \qquad E_a(v) = v^\top g_a v = \|J v\|_2^2 + a \|v\|_2^2 \ge a \|v\|_2^2 > 0.$$

Hot-swappable adapter updates $\Delta w$ are projected into the low-curvature orthogonal complement ($J \Delta w \approx 0$), giving exact non-interference on retained behaviour ($J(w + \Delta w) = J w$) with strictly bounded quadratic cost $a \|\Delta w\|_2^2$.

---

### Layer 2: Removing Remaining Asymptotic Ceilings (`P8–P14`)

#### P8. Algebraic Fast-Weight Compilation (Replacing $O(T^2)$ KV-Cache Re-Reading)
Re-reading a long context through attention at every decoding step costs $O(T^2)$ time and $O(T)$ memory traffic. Hone tests closed-form **Woodbury / Wishart rank-$r$ fast-weight compilation**: a document or context segment with key/value representations $(U, V) \in \mathbb{R}^{d \times r}$ is compiled in one pass—zero backpropagation—into a reversible linear operator patch $\Delta T_{\mathrm{doc}}$ using the ridge-stabilised inverse:

$$(a I + U U^\top)^{-1} = \frac{1}{a} I - \frac{1}{a^2} U \left(I_r + \frac{1}{a} U^\top U\right)^{-1} U^\top, \qquad a > 0.$$

Forward evaluation costs $O(d \cdot r)$ per step (independent of document length $T$), and unloading the document subtracts $\Delta T_{\mathrm{doc}}$ with exact algebraic reversibility.

#### P9. Multigrid / Coarse-to-Fine Renormalisation Refinement
Left-to-right token generation propagates global constraints (e.g., matching types, global parity, end-of-proof dependencies) only across $O(N^2)$ causal paths. Hone introduces a multi-scale **V-cycle refinement hierarchy** with restriction $R$, prolongation $P = R^\top$, and Galerkin coarse operator $A_c = P^\top A P$:

$$Z_{\ell+1} = R_\ell Z_\ell, \qquad Z_\ell^{\mathrm{corr}} = Z_\ell + P_\ell \left(T_{\theta,\ell+1}^{\mathrm{coarse}}(Z_{\ell+1}) - Z_{\ell+1}\right).$$

Coarse levels settle global invariants in $O(N/2^\ell)$ steps before fine levels resolve local blocks and discrete symbols, targeting $O(N)$ global constraint propagation.

#### P10. Data-Gauge Quotient Training
Standard pretraining forces compact weights to memorise arbitrary surface variations within exact equivalence classes ($\alpha$-renamed ASTs, commutative expression permutations, equivalent normal forms). Hone applies a deterministic canonicaliser $Q : \mathcal{X} \to \mathcal{X}/\!\sim$ satisfying $Q(g \cdot x) = Q(x)$ prior to loss evaluation:

$$\mathcal{L}_{\mathrm{quot}}(\theta) = \frac{1}{N} \sum_{i=1}^N \ell\!\left(f_\theta(Q(x_i)),\; Q(y_i)\right).$$

Because $\mathcal{L}_{\mathrm{quot}}(g \cdot x) - \mathcal{L}_{\mathrm{quot}}(x) \equiv 0$, zero parameter capacity is spent modelling non-semantic orbit directions.

#### P11. Fast Structured Orthogonal Butterfly / Givens / Householder / Cayley Operators
Dense $d \times d$ projections inside $T_\theta$ require $d^2$ parameters and $O(d^2)$ memory traffic per refinement step. Hone replaces dense square blocks with compositions of $O(\log d)$ structured orthogonal factors—butterfly networks of 2D rational Cayley rotations $C(c, s)$ and Householder reflections $H_u = I - \frac{2}{\|u\|_2^2} u u^\top$:

$$C(c, s) = \frac{1}{c^2 + s^2}\begin{pmatrix} c^2 - s^2 & -2cs \\ 2cs & c^2 - s^2 \end{pmatrix} \in SO(2), \qquad H_u^\top H_u = I, \quad H_u^2 = I.$$

Orthogonality and spherical norm preservation hold *by construction* (zero orthogonalisation overhead), cutting parameter and traffic complexity from $O(d^2)$ to $O(d \log d)$ (a $\sim 340\times$ reduction at $d = 4096$).

#### P12. Delta-Sparse / Event-Driven Predictive Refinement
In a contractive iterative loop, most coordinates converge early while a small active subset resolves hard constraints. Exploiting exact linearity of operator blocks, Hone propagates only thresholded state deltas $\Delta x_k = x_k - x_{k-1}$:

$$\tilde{\Delta}_{k,i} = \begin{cases} \Delta x_{k,i} & |\Delta x_{k,i}| > \varepsilon, \\ 0 & |\Delta x_{k,i}| \le \varepsilon, \end{cases} \qquad M x_k \approx M x_{k-1} + M \tilde{\Delta}_k.$$

Settled coordinates ($\tilde{\Delta}_{k,i} = 0$) trigger strictly zero reads and zero FLOPs, causing compute per iteration to decay geometrically alongside residual error.

#### P13. Alternating Neuro-Algebraic Proximal Splitting
Bolting external JSON tool calls onto a language model interrupts latent inference and relies on brittle string parsing. Hone embeds exact algebraic and constraint projections $\Pi_{\mathcal{C}}$ (syntax masks, type invariants, unit/conservation polytopes, exact arithmetic checks) directly inside the refinement loop via proximal / Douglas–Rachford splitting:

$$x_{k+1} = \Pi_{\mathcal{C}}\!\left(T_\theta(x_k, c)\right) \quad \text{or} \quad \begin{cases} y_k = \mathrm{prox}_{\gamma f}(x_k), \\ z_k = \Pi_{\mathcal{C}}(2 y_k - x_k), \\ x_{k+1} = x_k + \rho (z_k - y_k). \end{cases}$$

When $\Pi_{\mathcal{C}}$ is non-expansive ($\|\Pi_{\mathcal{C}}(u) - \Pi_{\mathcal{C}}(v)\| \le \|u - v\|$) and $T_\theta$ is $L$-contractive, the alternating neuro-algebraic loop $\Pi_{\mathcal{C}} \circ T_\theta$ preserves the exact geometric contraction rate $L$.

#### P14. $O(1)$-Memory Implicit Fixed-Point Local Training and Proof-Carrying Operator Patches
Backpropagating through $K$ unrolled iterations costs $O(K)$ activation memory—prohibitive on local devices. At a converged fixed point $x^* = T_\theta(x^*, c)$, the Implicit Function Theorem yields exact parameter gradients with $O(1)$ depth memory by solving a single linear adjoint fixed point:

$$\left(I - \frac{\partial T_\theta}{\partial x}\Big|_{x^*}\right)^\top v = \frac{\partial \mathcal{L}}{\partial x^*}, \qquad \frac{d\mathcal{L}}{d\theta} = \left(\frac{\partial T_\theta}{\partial \theta}\Big|_{x^*}\right)^\top v,$$

with perturbation sensitivity bounded by $\|(I - J)^{-1}\| \le (1 - L)^{-1}$. Paired with a canonical quotient basis (`P2`), a Wishart non-interference certificate (`P7`), and an exact deterministic verifier witness, learned local skills serialise as **kilobyte proof-carrying operator patches** $(\Delta W, \Pi_{\mathrm{cert}}, \mathrm{witness})$ that compose additively ($\langle \Delta_1 v, \Delta_2 v \rangle = 0 \implies \|(\Delta_1 + \Delta_2)v\|^2 = \|\Delta_1 v\|^2 + \|\Delta_2 v\|^2$) for zero-trust peer-to-peer skill exchange.

---

## 3. Pre-Registered Falsifiable Hypotheses (`H1–H14`), Matched Controls, and Kill Gates

Every experiment in the Scale-1 (`15M–30M` parameters) and Scale-2 (`125M–350M` parameters) ablation ladders is compared against a strong modern baseline: an **iso-parameter and iso-FLOP RMSNorm + RoPE + SwiGLU + GQA Transformer** trained on the identical tokeniser, data order, learning-rate schedule, and random seeds ($S \ge 5$ seeds at Scale-1; $S \ge 3$ seeds at Scale-2), plus a **mechanism-specific matched null control** designed to rule out incidental confounders. Multiple testing across hypotheses is controlled via Holm–Bonferroni correction ($\alpha_{\mathrm{FWER}} = 0.05$).

| ID | Mechanism | Primary Falsifiable Prediction | Matched Baseline & Mechanism-Specific Null Control | Pre-Committed Kill Gate (`Gate H*`) | Promotion Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H1** | Decoupled Addressable Memory vs Compact Core | Moving static fact tables to sparse addressable memory $\mathcal{M}$ cuts active core parameters by $\ge 2\times$ at matched reasoning accuracy and factual recall. | Iso-total-byte dense Transformer + **Dense-Memory Null** (same byte budget placed in dense MLP width without sparse addressing). | **Kill** if decoupled core loses $> 2.0\text{ pp}$ on held-out reasoning or $> 3.0\text{ pp}$ on long-tail recall vs iso-byte dense null across seeds. | $\ge 2.0\times$ smaller active SRAM core with non-inferior reasoning ($\Delta \ge -0.5\text{ pp}$) and $\ge +3.0\text{ pp}$ recall/byte vs dense null ($p_{\mathrm{Holm}} < 0.05$). |
| **H2** | Canonical $S^{d-1}$ Gauge + `0-bpw` RoPE Key-Bias & Poisson Init | Fixing radial gauge on $S^{d-1}$ and separating $R_t(b_k)$ eliminates sub-3-bit quantisation collapse and accelerates convergence vs un-gauged baselines. | Standard RMSNorm/RoPE Transformer + **Un-Gauged Euclidean Quantisation Null** (identical PTQ/QAT bit-width without $S^{d-1}$ norm-fixing or key-bias split). | **Kill** if 2.1–2.6 bpw perplexity degrades $> 15\%$ over FP16 baseline or fails to beat un-gauged null by $\ge 20\%$ relative PPL reduction. | 2-bit/ternary quantised PPL within $\le 8\%$ of FP16 AND $\ge 25\%$ relative PPL improvement over un-gauged null ($p_{\mathrm{Holm}} < 0.05$). |
| **H3** | Adaptive-Depth Contractive Iteration & Residual Halting | Weight-tied contractive iteration with residual halting achieves lower validation loss and higher algorithmic accuracy per byte than iso-FLOP fixed-depth networks. | Iso-FLOP unrolled Transformer + **Fixed-Depth Loop Null** (identical weight-tied $T_\theta$ run for fixed mean steps $\bar{K}$ with no adaptive halting). | **Kill** if residual halting diverges ($\|x_{k+1}-x_k\|$ non-monotone on $> 5\%$ tokens) OR fails to save $\ge 15\%$ mean FLOPs at matched accuracy vs fixed-depth loop null. | $\ge 20\%$ mean FLOP reduction at matched or better held-out accuracy vs fixed-depth null AND positive correlation ($r \ge 0.5$) between halting depth $K$ and ground-truth task difficulty. |
| **H4** | Continuous Latent Refinement Buffer + Discrete Codec | Refining $K$ steps in continuous latent space prior to token emission beats discrete chain-of-thought at matched FLOPs on multi-step symbolic/planning tasks. | Iso-FLOP discrete autoregressive Transformer + **Single-Step Codec Null** ($K=1$ latent step with extra codec width matching FLOPs). | **Kill** if $K > 1$ continuous latent refinement fails to outperform single-step codec null by $\ge +2.0\text{ pp}$ on held-out multi-step benchmarks. | $\ge +4.0\text{ pp}$ accuracy over single-step null and $\ge 25\%$ fewer emitted tokens at matched accuracy vs discrete CoT baseline ($p_{\mathrm{Holm}} < 0.05$). |
| **H5** | Failure-Boundary / Surprise-Weighted MDL Objective | Unit-mean failure reweighting $w_{it} = 1 + p_{it} - \bar{p}_i$ improves held-out hard-boundary accuracy and reduces commission errors without hurting general perplexity. | Standard flat cross-entropy + **Flat-CE Null** (identical compute budget with $w_{it} \equiv 1$) and **Scrambled-Weight Null** (random permutation of $w_{it}$ across positions). | **Kill** if general validation PPL regresses $> 1.5\%$ OR hard-boundary accuracy gain over flat-CE / scrambled-weight nulls is $< +1.5\text{ pp}$. | $\ge +3.0\text{ pp}$ held-out accuracy gain and $\ge 3.0\text{ pp}$ commission-error drop over both flat-CE and scrambled-weight nulls with $\le 0.5\%$ PPL overhead ($p_{\mathrm{Holm}} < 0.05$). |
| **H6** | Native Low-Bit Spherical Voronoi / Ternary SRAM Kernel | Multiplier-free C11 AVX2/NEON ternary/Voronoi kernels achieve $\ge 2.5\times$ real CPU tok/s and $\ge 2.0\times$ lower J/tok vs FP16/INT8 baselines at iso-accuracy. | Standard FP16 and INT8 GEMV CPU runtimes (`llama.cpp`/BLAS reference) + **Naive Unpacked Ternary Null** (scalar float multiply with $\{-1,0,+1\}$ weights). | **Kill** if verified C11 SIMD kernel achieves $< 1.8\times$ wall-clock speedup over INT8 reference or $> 10^{-4}$ numerical divergence against exact $\mathbb{Z}/\mathbb{Q}$ oracle. | Exact bit-for-bit oracle agreement on integer arithmetic, $\ge 2.5\times$ tok/s over INT8, and $\ge 2.0\times$ J/tok reduction measured via hardware power telemetry. |
| **H7** | Wishart-Pullback Orthogonal Micro-Plasticity Adapters | Projecting updates under $g_a = J^\top J + aI$ ($a_{\mathrm{rel}} \approx 0.05$) enables new-skill adaptation with $< 1\%$ forgetting on retained domains. | Unconstrained LoRA + **Un-Damped $a=0$ Pullback Null** and **Random-Orthogonal Subspace Null** (matched rank $r$, random projector). | **Kill** if Wishart-projected adapter retains $< 95\%$ of base accuracy OR fails to beat both $a=0$ and random-orthogonal nulls on target-vs-retention Pareto frontier. | $\ge 98\%$ retained-domain accuracy with $\ge 90\%$ of unconstrained target-skill gain, beating both $a=0$ and random-orthogonal nulls ($p_{\mathrm{Holm}} < 0.05$). |
| **H8** | Algebraic Fast-Weight Compilation (Woodbury Rank-$r$) | Closed-form rank-$r$ compilation $\Delta T_{\mathrm{doc}}$ retains long-context retrieval at $O(1)$ per-token forward cost vs $O(T)$ KV-cache streaming, with exact unload reversibility. | Full sliding-window KV attention + **Naive KV-Eviction Null** (identical fixed byte budget using LRU/heavy-hitter eviction without Woodbury compilation). | **Kill** if long-context retrieval drops $> 5\text{ pp}$ vs matched-byte KV eviction OR post-unload divergence from base model exceeds $10^{-6}$ in FP32. | $\ge +5\text{ pp}$ long-context recall over matched-byte KV-eviction null at $\ge 3\times$ lower memory traffic for $T \ge 8192$, with exact numerical unload reversibility. |
| **H9** | Multigrid / Coarse-to-Fine Renormalisation Refinement | V-cycle coarse-to-fine refinement cuts global constraint errors and scales $O(N)$ vs $O(N^2)$ left-to-right decoding on long-range structural tasks. | Standard causal Transformer + **Single-Scale Parallel Refinement Null** (same non-autoregressive step count without coarse-grid restriction/prolongation). | **Kill** if V-cycle fails to beat single-scale parallel null by $\ge +3\text{ pp}$ on long-range constraint tasks or fails empirical sub-quadratic wall-clock scaling. | $\ge +5\text{ pp}$ accuracy over single-scale null on global-invariant tasks (syntax/type/graph parity) with verified $O(N^{1+\delta})$ ($\delta < 0.25$) latency scaling. |
| **H10** | Data-Gauge Quotient Training | Training on deterministic canonical representatives $Q(x)$ improves sample efficiency and out-of-distribution structural generalisation at small parameter scales. | Identical model trained on raw un-canonicalised corpus + **Data-Augmentation Null** (same compute spent on random equivalence-preserving augmentations instead of quotienting). | **Kill** if canonicalised training fails to reach baseline validation accuracy in $\le 0.85\times$ tokens OR loses $> 1\text{ pp}$ on raw un-canonicalised test inputs after wrap-around $Q(\cdot)$. | $\ge 25\%$ fewer training tokens to reach target accuracy AND $\ge +3\text{ pp}$ OOD structural invariance vs both raw and augmentation nulls ($p_{\mathrm{Holm}} < 0.05$). |
| **H11** | Fast Structured Orthogonal Butterfly / Cayley Operators | Replacing dense $O(d^2)$ blocks inside $T_\theta$ with $O(d \log d)$ butterfly/Cayley/Householder factors maintains accuracy while cutting active weights and bandwidth $\ge 4\times$ (Scale-1) / $\ge 20\times$ (Scale-2+). | Dense $O(d^2)$ refinement core + **Unstructured Magnitude-Pruned / Low-Rank Null** (exact same active parameter count without structured $O(d)$ orthogonality). | **Kill** if structured orthogonal blocks lose $> 2.5\%$ validation PPL vs iso-FLOP dense core OR underperform iso-parameter low-rank/pruned null. | Within $\le 1.5\%$ PPL of full dense core while beating iso-parameter low-rank null by $\ge 5\%$ relative PPL and cutting weight DRAM traffic $\ge 4\times$ at Scale-1 ($\ge 16\times$ at Scale-2). |
| **H12** | Delta-Sparse / Event-Driven Predictive Refinement | Propagating only $|\Delta x_{k,i}| > \varepsilon$ cuts later-iteration MACs by $\ge 50\%$ with negligible accuracy degradation. | Dense full-state iterative loop + **Random Coordinate-Masking Null** (identical per-step sparsity ratio selected uniformly at random). | **Kill** if $\ge 50\%$ active sparsity degrades accuracy by $> 1.0\text{ pp}$ OR fails to beat random coordinate-masking null by $\ge +2.5\text{ pp}$ at matched sparsity. | $\ge 55\%$ average MAC reduction across iterations $k \ge 2$ with $\le 0.3\text{ pp}$ accuracy delta and $\ge +3.0\text{ pp}$ margin over random-masking null ($p_{\mathrm{Holm}} < 0.05$). |
| **H13** | Alternating Neuro-Algebraic Proximal Splitting | Embedding exact projections $\Pi_{\mathcal{C}}$ inside $x_{k+1} = \Pi_{\mathcal{C}}(T_\theta(x_k))$ achieves strict constraint satisfaction and higher solution accuracy than external post-hoc tool retries. | Unconstrained refinement loop + **Post-Hoc Rejection/Tool-Retry Null** (identical verifier budget applied only after full decoding). | **Kill** if in-loop proximal projection breaks convergence (oscillation on $> 3\%$ tasks) OR fails to beat post-hoc rejection null at matched verifier calls. | $100\%$ hard constraint satisfaction on certified invariant suites AND $\ge +5\text{ pp}$ pass@1 over post-hoc rejection null at identical verifier call budget. |
| **H14** | $O(1)$-Memory Implicit Fixed-Point Training & Proof-Carrying Patches | Implicit adjoint training matches unrolled BPTT accuracy at $O(1)$ depth memory, and orthogonal proof-carrying patches compose across $\ge 4$ skills with $< 1\%$ interference. | Unrolled $K$-step BPTT + **Truncated 1-Step BPTT Null** (for training) and **Uncertified Naive Patch-Sum Null** (for multi-skill composition). | **Kill** if implicit adjoint diverges or trails full BPTT by $> 2\%$ PPL at $K \ge 8$, OR if composing 4 certified patches degrades any retained skill by $> 2\text{ pp}$. | Within $\le 0.5\%$ PPL of full BPTT at $\ge 4\times$ lower peak activation memory ($K \ge 8$), AND $\le 0.5\text{ pp}$ cross-skill interference across 4 composed KB-sized patches vs uncertified null. |

---

## 4. Braiding and Destructive-Interference Protocol

Individual wins (`H1–H14`) do not guarantee positive composition. Before promoting any multi-pillar configuration to `Hone-0` (Scale-2), Hone runs an explicit **pairwise and full-stack braiding audit**:

1. **Additive / Multiplicative Synergy Check:** Every promoted pair $(A, B)$ must beat $\max(A, B)$ on the composite local-efficiency frontier (held-out task accuracy per active byte and per joule).
2. **Destructive-Interference Kill Test:** Explicitly test high-risk seams:
   - *Quantisation $\times$ Contraction (`H2`+`H3`+`H6`):* check whether low-bit rounding introduces limit cycles that defeat residual halting; require rational margin $L_{\mathrm{eff}} + \delta_{\mathrm{quant}} < 1$.
   - *Structured Orthogonal $\times$ Delta Sparsity (`H11`+`H12`):* check whether butterfly mixing spreads sparse deltas too rapidly across coordinates; measure empirical sparsity retention per butterfly stage.
   - *Proximal Projection $\times$ Implicit Adjoint (`H13`+`H14`):* check Clarke/subgradient stability at active constraint boundaries; fall back to smoothed Moreau envelope $\mathrm{prox}_{\gamma}$ if raw hard projection causes adjoint variance blow-up.
   - *Woodbury Fast Weights $\times$ Wishart Adapters (`H8`+`H7`):* verify subspace orthogonality between ephemeral compiled document patches and persistent micro-plasticity adapters.

Any seam exhibiting destructive interference is logged publicly as an obstruction and either redesigned with a formal repair or decoupled.

---

## 5. Honest Prior-Art and Novelty Attribution (`N0` / `N1` / `N2`)

Hone starts at **`N0` (known mathematical primitives)** on every classical operator and **`N1` (verified component anchors)** on prior empirical studies, reserving **`N2`** strictly for newly verified end-to-end structural compositions or theorems that survive adversarial testing.

### 5.1 External Literature Anchors (`N0` / `N1`)
- **Adaptive & Looped Iterative Depth (`H3`, `H14`):** Bai et al. (Deep Equilibrium Models, 2019, `N0`); Dehghani et al. (Universal Transformers, 2019, `N0`); Zeng et al. (`arXiv:2612.13385`, Looped MoE: `+0.74%` parameters matching `+38%` depth upcycling, `8×` repeat achieving `-0.072` / `-11%` validation loss and `11%–36%` fewer test-time tokens, `N1`).
- **Curvature-Regularised & Anisotropic Quantisation (`H2`, `H6`, `H7`):** Pan et al. (`arXiv:2611.39190`, `CMPQ`: input-aware anisotropic Hessian damping $\hat{H}_\ell = H_\ell + \lambda \tilde{V}_\ell$, `N1`); Birnick & Saab (`arXiv:2609.14706`, Kronecker Hessian mismatch analysis, `N1`); Ma et al. (1.58-bit ternary architectures, `N0`).
- **Manifold Pretraining & Rotary Bias Geometry (`H2`, `H10`):** Hong et al. (`arXiv:2611.38504`, Manifold Pretraining: `+49.9 pp` numerical accuracy at `8%–30%` training time with zero cross-manifold interference across six manifolds, `N1`); Wu et al. (`arXiv:2612.12933`, Poisson-kernel pre-rotation Q/K bias initialisation cutting tokens `-39%` on 5B sparse MoE, `N1`).
- **Failure-Boundary Credit Reweighting (`H5`):** Zhang (`arXiv:2612.11646`, failure-only reread credit $w_{it} = 1 + p_{it} - \bar{p}_i$: `+7.42 pp` accuracy and `-8.58 pp` commission errors across `12/12` seeds at `1.39%` overhead, `N1`).
- **Layer-2 Classical Operator Foundations (`H8–H14`):** Sherman–Morrison–Woodbury fast weights and linear associative memory (`N0`); Algebraic Multigrid Galerkin coarsening (`N0`); Dao et al. Monarch/Butterfly structured matrices and Cayley orthogonal parameterisations (`N0`); event-driven delta networks (`N0`); Douglas–Rachford / ADMM proximal splitting (`N0`); Implicit Function Theorem adjoints (`N0`).

### 5.2 Prior Open Component Anchors from Our Laboratories (`N1`)
- **Wishart Ridge Regularisation (`Moissanite-Labs/pc-wsc`):** $H_a = H + aI$ ($a = 0.15$) cures $a = 0$ Wishart rank collapse on `Qwen3.5-9B` (3-bit PPL `507.9k → 24.53`, 2-bit `1911 → 27.36`, `19.8×` lower cosine distance than round-to-nearest), with two-sided bilinear Kronecker risk lifting top-1 accuracy `5.03×` (`0.1188 → 0.5813`).
- **Wishart Pullback Subspace Attribution (`Moissanite-Labs/pc-wsc`):** Live two-family validation (`Qwen3.5-9B` and `Gemma-4-E4B`) confirms $a = 0$ collapses ($\kappa \approx 10^{12}$, stability `0.018 / 0.029`), whereas $a_{\mathrm{rel}} = 0.05$ achieves stability `0.990 / 0.956`, fidelity `0.998 / 0.999`, and `3.93× / 2.67×` live KL sensitivity over scrambled nulls (`38.5× / 9.67×` over bottom subspace, $p_{\mathrm{Holm}} = 0.0072$).
- **Linear-RoPE `0-bpw` Key-Bias Gauge (`Moissanite-Labs/siliquant`, `Moissanite-Labs/silikernels`, `Foundation-0/math0`):** Algebraic separation of $R_t(b_k)$ recovers 2-bit KV quantisation (`WT2 PPL 21,926 → 14.242` at `2.0897 bpw`; `12.251` PPL and `40/40` NIAH at `2.5625 bpw`).
- **Spherical Quotient & $SO(d)$ Gram Geometry (`ahrazzle/caelis-v1`, `aska-physical/optifab`, `Moissanite-Labs/holosphere`):** Radial $S^{d-1}$ Gram lifting $G = \hat{X}\hat{X}^\top$ eliminates `35.5%–57.0%` Cartesian $SO(3)$ equivariance defect down to machine precision (`max err ≤ 8.10e-16`).

### 5.3 Historical Exact-Operator Resonance (`Foundation-0/bayt-al-hikma`, Own-Terms-First)
Strict own-terms analysis of classical mathematical treatises documents two structural ancestors of Hone's core operators without anachronistically attributing modern ML vocabulary to them:
- **Ghiyāth al-Dīn Jamshīd al-Kāshī (`1427 CE`, *Risāla al-Watar wa-l-Jayb*):** Solved the trisection cubic for $\sin 1^\circ$ via an explicit contractive fixed-point iteration with exact contraction constant $L = 1/625$ and iterative digit refinement—an exact classical witness to geometric fixed-point convergence under bounded Lipschitz contraction (`H3`).
- **Naṣīr al-Dīn al-Ṭūsī (`1261 CE`, *al-Tadhkira fī ʿIlm al-Hayʾa*):** Decomposed linear oscillation into counter-rotating circular operators (the Ṭūsī couple) and analysed its spherical $S^2$ extension, where exact formal auditing exhibits the non-zero hippopede lateral-deviation obstruction (`288/3125` in exact $\mathbb{Q}$)—a direct geometric cautionary witness that planar orthogonal factorisations do not transfer naively to curved manifolds without explicit curvature accounting (`H2`, `H11`).

---

## 6. Machine-Checked Pure-`Init` Lean `4.36.0` Structural Core

Before training a single neural parameter, the algebraic foundations of all fourteen hypotheses (`H1–H14`) are formalised in `lean/HoneCore/` using **Pure-`Init` Lean `4.36.0`** (zero Mathlib, zero `sorry`, `-DwarningAsError=true`, **literal `[]` axioms**—no `propext`, no `Classical.choice`, no `Quot.sound`—independently verified by `VerifyAxioms.lean` and `leanchecker --fresh`):

| Lean Module | Hypotheses Covered | Theorems (`[]` Axioms) | Core Certified Invariants |
| :--- | :--- | :---: | :--- |
| `HoneCore/GaugeInvariance.lean` | `H2` | 14 | Radial scale invariance of squared cosine in 2D/4D; exact linear-RoPE key-bias split & logit separation; exact $SO(2)$ rotary norm and inner-product preservation. |
| `HoneCore/ContractiveRefinement.lean` | `H3`, `H5` | 11 | Exact geometric contraction induction $q^n d_n \le p^n d_0$; strict residual descent; Banach halting envelope; exact unit-mean conservation, upper bound, and flat-sequence invariance of $w_{it} = 1 + p_{it} - \bar{p}_i$. |
| `HoneCore/WishartPullback.lean` | `H7` | 9 | Strict positive-definiteness of $g_a = J^\top J + aI$ ($a > 0$); rank-1 determinant collapse $\det(uu^\top) = 0$ vs strictly positive ridge determinant; exact orthogonal adapter zero-drift & Pythagorean decoupling. |
| `HoneCore/SphericalQuantization.lean` | `H2`, `H6` | 9 | Exact equivalence of spherical Voronoi minimum-error & maximum-dot lookup; quadratic un-gauged radial error blow-up; canonical bounded distortion; exact multiplier-free ternary MAC equivalence $\sum q_i x_i = \sum_+ x_i - \sum_- x_i$; Lagrange Gram determinant $SO(2)$ invariance. |
| `HoneCore/Layer2Operators.lean` | `H8–H14` | 25 | Exact rank-1 Woodbury inverse, strict ridge denominator positivity & exact unload reversibility (`H8`); Galerkin coarse-grid energy conservation & restriction-prolongation adjointness (`H9`); exact quotient-loss & empirical-risk orbit invariance (`H10`); exact Cayley & Householder $SO(2)/O(2)$ norm preservation & involution (`H11`); exact delta-sparse incremental update & settled-coordinate zero work (`H12`); orthogonal projection non-expansiveness & composed $\Pi_{\mathcal{C}} \circ T_\theta$ contraction (`H13`); Banach fixed-point perturbation sensitivity bound & orthogonal proof-carrying patch additive energy (`H14`). |
| **Total** | **`H1–H14`** | **68 / 68** | **Zero `sorry`, zero custom axioms, zero classical/propext/quotient axioms (`[]`), `leanchecker --fresh RC=0`.** |

> **Scope note:** These 68 Lean theorems certify exact algebraic and geometric invariants over $\mathbb{Z}$ and $\mathbb{N}$ (cleared-denominator exact arithmetic). They prove that the mathematical mechanisms are structurally sound and free of hidden algebraic contradictions; they do **not** claim empirical neural scaling gains prior to running the pre-registered experiments in Section 3.

---

## 7. Pre-Registration Sealing & Amendment Policy

1. This file is hashed via SHA-256 and logged prior to executing Scale-1 or Scale-2 neural training runs.
2. Any post-sealing modification to `H1–H14`, kill gates, or matched nulls must be appended as a dated **Addendum** preserving the original text verbatim, never silently overwritten.
3. Both **promoted wins** and **falsified / killed mechanisms** will be published openly alongside exact reproduction scripts, random seeds, and hardware telemetry in `Moissanite-Labs/hone`.

---

## Addendum A (2026-12-11): Deep Horizon & Physical Bedrock (Layers 3–6, `H15–H23`, Four Hard Walls, and Diminishing-Returns Stop Sign)

**Pre-Addendum Sealed Digest (`H1–H14`, Sections 1–7 verbatim above):**  
`sha256: 9c006412158d58d0b05be96062cd007c85626c25ac2d5c96cd1e267e650d4c41`

Applying the same retrodictive interrogation recursively—asking *why* Layer 2 itself retained hidden assumptions, then questioning Layer 3, then Layer 4, until the question collides with fundamental mathematical and physical limits—extends Hone from `H1–H14` to **`H1–H23` across six strata**. Sections 1–7 remain untouched and remain the immediate execution contract for Scale-1 (`15M–30M`) and Scale-2 (`125M–350M`); Layers 3–5 below define the deep horizon pre-registered before any exploration begins, while Layer 6 marks the exact diminishing-returns stop sign.

---

### A.1 Layer 3 — Questioning Layer 2 (`P15–P19` / `H15–H19`)

Layer 2 removed the dominant asymptotic ceilings ($O(T^2)$, $O(N^2)$, $O(d^2)$, $O(L)$), yet still inherited five structural assumptions: a fixed-width single-curvature ambient space $\mathbb{R}^d$ (or $S^{d-1}$ alone), convergence to a single point $x^*$, a frozen training-time accuracy-energy trade-off, passive one-shot observation of inputs, and uniform digital CMOS execution for both smooth mixing and crisp constraint enforcement.

#### P15. Dynamic-Rank Mixed-Curvature Fibre Bundles
Hierarchies (trees, ASTs, proofs) suffer exponential distortion in flat or positively curved spaces; periodic/angular structures belong on $S^m$; conservative phase dynamics belong on symplectic spaces; exact finite choices belong on discrete fibres. Rather than forcing every input through a fixed-dimension ambient space $\mathbb{R}^D$, Hone allocates active rank dynamically across a mixed-curvature product bundle:

$$\mathcal{F}_t = \mathbb{H}^{k_t} \times S^{m_t} \times \mathcal{S}_{\mathrm{symp}}^{2r_t} \times \mathcal{D}_t, \qquad d_{\mathrm{active}}(t) = k_t + m_t + 2 r_t + |\mathcal{D}_t| \le D.$$

Each fibre carries its own exact algebraic structure—Lorentz boosts preserving $Q(x, y) = x^2 - y^2$ on $\mathbb{H}^k$, Cayley rotations preserving $\|x\|_2^2$ on $S^m$, and area-preserving shears/rotations preserving $\omega((x_1, p_1), (x_2, p_2)) = x_1 p_2 - p_1 x_2$ on $\mathcal{S}_{\mathrm{symp}}^{2r}$—while unallocated capacity $D - d_{\mathrm{active}}(t)$ stays idle.

#### P16. Set-Valued / Multi-Modal Distributional Refinement
Forcing a refinement loop to collapse onto a single fixed point $x^*$ destroys genuine ambiguity (under-specified prompts, multiple valid proof branches, competing diagnoses) and manufactures overconfident hallucinations. Hone replaces point trajectories with a compact set-valued / multi-modal ensemble $\mathcal{U}_k = \{x_k^{(1)}, \dots, x_k^{(m)}\}$ (or feasible polytope) that splits along negative-curvature directions when ambiguity is detected and contracts geometrically as constraints arrive:

$$\mathcal{U}_{k+1} = \Pi_{\mathcal{C}}\!\left(T_\theta(\mathcal{U}_k, c)\right), \qquad \mathcal{U}_{k+1} \subseteq \mathcal{U}_k \implies \operatorname{Vol}(\mathcal{U}_{k+1}) \le \operatorname{Vol}(\mathcal{U}_k).$$

Symmetric mode splitting preserves the barycentre ($c \mapsto \{c + \delta, c - \delta\}$) while surfacing explicit geometric uncertainty volume $\operatorname{Vol}(\mathcal{U}_k)$ rather than a post-hoc softmax scalar.

#### P17. Runtime Pareto-Front Conditioning
Training separate checkpoints for fast/draft, balanced, and high-rigour modes fragments storage and throws away shared structure. Hone conditions $T_\theta$ directly on a live primal-dual resource price vector $\boldsymbol{\beta} = (\beta_{\mathrm{compute}}, \beta_{\mathrm{bits}}, \beta_{\mathrm{risk}}) \in \mathbb{R}_{\ge 0}^3$:

$$x^*(\boldsymbol{\beta}) = \arg\min_{x} \Big[\,\ell(x) + \beta_{\mathrm{compute}} C_{\mathrm{comp}}(x) + \beta_{\mathrm{bits}} C_{\mathrm{bits}}(x) + \beta_{\mathrm{risk}} C_{\mathrm{risk}}(x)\,\Big].$$

By exact primal-dual revealed-preference monotonicity, raising any price $\beta'_i > \beta_i$ guarantees non-increasing optimal resource expenditure $C_i(x^*(\boldsymbol{\beta}')) \le C_i(x^*(\boldsymbol{\beta}))$, allowing a single compact checkpoint to sweep the entire accuracy–energy–rigour Pareto frontier on demand.

#### P18. Closed-Loop Active Experimental Refinement
Passive inference takes a fixed context and tries to squeeze precision from static correlations, requiring $O(1/\varepsilon^2)$ passive samples to resolve ambiguous hypotheses. When uncertainty volume $\operatorname{Vol}(\mathcal{U}_k)$ remains above threshold, Hone emits a targeted information-gain query—a deterministic verifier check, unit test, symbolic substitution, or counterfactual probe—selected to bisect the surviving feasible set:

$$2\,\operatorname{Vol}(\mathcal{U}_{k+1}) \le \operatorname{Vol}(\mathcal{U}_k) \implies 2^n \operatorname{Vol}(\mathcal{U}_n) \le \operatorname{Vol}(\mathcal{U}_0).$$

Active bisection contracts hypothesis uncertainty in $O(\log(1/\varepsilon))$ probes instead of passive $O(1/\varepsilon^2)$ sampling.

#### P19. Thermodynamics-Native Analog / Digital Split
General-purpose digital CMOS spends most of its energy toggling 32-bit/16-bit floating-point logic gates to approximate smooth linear mixing, while exact constraint checks need crisp discrete logic. Because Hone's refinement operator already separates unitary $O(d \log d)$ butterfly mixing (`P11`) from non-expansive exact projection $\Pi_{\mathcal{C}}$ (`P13`), it maps cleanly onto a **heterogeneous physical split**:
- **Soft unitary mixing $T_\theta$:** executed on in-memory crossbar, stochastic-bit, or passive photonic Mach–Zehnder interferometer (MZI) butterfly meshes whose cascaded $2 \times 2$ unitary stages conserve norm physically without digital multipliers.
- **Exact constraint projection $\Pi_{\mathcal{C}}$:** executed strictly on crisp, low-area digital logic, where non-expansiveness guarantees that analog noise perturbations are never amplified across the projection boundary ($\|\Pi_{\mathcal{C}}(x + e) - \Pi_{\mathcal{C}}(x)\| \le \|e\|$).

---

### A.2 Layer 4 — Questioning Layer 3 (`P20–P22` / `H20–H22`)

Layer 3 still assumes that the coordinate basis of $T_\theta$ is fixed once trained, that sensory inputs must be reconstructed in full before reasoning, and that the discrete concept vocabulary $(E_{\mathrm{in}}, D_{\mathrm{out}})$ is frozen for life.

#### P20. Stall-Triggered Reflexive Basis / Symmetry Discovery
When an iterative refinement trajectory encounters a problem misaligned with its trained basis, residual contraction stalls ($\rho_k = \|x_{k+1} - x_k\| / \|x_k\| \to 1$, violating target ratio $p/q < 1$). Instead of wasting iterations grinding against a poorly aligned coordinate frame, Hone treats contraction stall as an explicit trigger to search a bounded Levin-ordered family of orthogonal/quotient basis folds $\phi \in \Phi_B$ inside the loop:

$$x'_{k} = \phi(x_k), \qquad \tilde{T}_\theta = \phi \circ T_\theta \circ \phi^{-1}, \qquad \sum_{\phi \text{ tried}} \mathrm{cost}(\phi) \le B_{\mathrm{Levin}}.$$

When $\phi$ is isometric (e.g., Cayley/Householder conjugation), contraction in the transformed basis transfers identically back to the original metric, while the strict Levin budget $B_{\mathrm{Levin}}$ ensures deterministic termination without colliding with uncomputability (Wall 1).

#### P21. Decision-Quotient / Blackwell-Sufficient Compression
Conventional models spend enormous bandwidth reconstructing nuisance sensory details (pixels, formatting trivia, irrelevant lexical surface) that have zero effect on downstream decisions or verifier outcomes. Hone applies **Blackwell-sufficient compression** directly at the sensory boundary: replace raw observation $X$ with a minimal sufficient statistic $S(X)$ for the downstream decision/verifier loss $\ell(x, a) = \tilde{\ell}(S(x), a)$:

$$I\!\left(S(X);\, A^*\right) = I\!\left(X;\, A^*\right), \qquad H\!\left(S(X)\right) \ll H\!\left(X\right).$$

Exact sufficiency guarantees zero decision-risk penalty relative to raw $X$, while discarding all nuisance reconstruction entropy before refinement begins.

#### P22. Dyadic Co-Evolving Operator / Concept Codebooks
A static BPE tokeniser trained years before deployment wastes bits re-encoding recurring project-specific abstractions, algebraic lemmas, and local user idioms. Hone treats the codec $(E_{\mathrm{in}}, D_{\mathrm{out}})$ as an incremental, **losslessly expandable dyadic concept codebook** co-evolving with the user and environment: a new macro/operator symbol of dictionary cost $C_{\mathrm{dict}}$ is promoted if and only if its recurring bit savings across $m$ instances strictly beat dictionary overhead ($C_{\mathrm{dict}} < m \cdot \Delta_{\mathrm{bits}}$), with exact left-inverse expansion ($\mathrm{expand}(\mathrm{compress}(x)) = x$) preserving compatibility across peers.

---

### A.3 Layer 5 — Physical Bedrock (`P23` / `H23`) and the Four Hard Walls

Layer 4 still assumes that internal refinement steps may erase intermediate bits freely at the thermodynamic cost of irreversible CMOS switching (`~10^{11}\, k_B T \ln 2` per bit in 2026 accelerators).

#### P23. Landauer-Optimal Reversible Refinement
Every bijective orthogonal mixing stage (`P11` / `P19`) is information-theoretically reversible: distinct input states never collide ($f(x_1) = f(x_2) \implies x_1 = x_2$), erasing strictly `0` bits and carrying a Landauer thermodynamic floor of `0 J`. Irreversible energy dissipation is physically required *only* when uncertainty is collapsed—merging branches in `H16`, projecting infeasible trajectories onto $\mathcal{C}$ in `H13`, or committing to a halting decision:

$$E_{\mathrm{step}} \ge k_B T \ln 2 \cdot \Delta H_{\mathrm{erased}}, \qquad E_{\mathrm{trajectory}} \ge (k_B T \ln 2) \sum_{k=1}^K b_{\mathrm{collapsed}, k}.$$

Hone introduces **`J / bit of uncertainty irreversibly collapsed`** as its physical efficiency metric, tracking the gap between real hardware and the thermodynamic floor rather than optimising floating-point operations per watt on redundant irreversible work.

#### The Four Hard Physical and Mathematical Bedrock Walls
Peeling beyond Layer 5 does not uncover another hidden engineering shortcut; it collides directly with four proved limits that bound *any* intelligence, biological or silicon:

1. **Wall 1 — Kolmogorov Uncomputability & Rice's Theorem (stops `H20`):** No general algorithm can compute the shortest programme or decide arbitrary semantic equivalence classes for all inputs. Reflexive basis discovery (`H20`) cannot be an unbounded universal symmetry oracle; it must remain a **bounded Levin-ordered search** over structured computable families with deterministic fallback.
2. **Wall 2 — Shannon Rate-Distortion & No-Free-Lunch Floor (stops `H21`):** Lossless compression cannot beat conditional entropy $H(Y \mid X)$, lossy compression cannot beat the rate-distortion frontier $R(D)$, and no fixed compact architecture beats uniform average performance across completely structureless distributions. Decision-quotient compression (`H21`) can only approach $R(D)$ for structured task families.
3. **Wall 3 — Second Law of Thermodynamics / Landauer Limit (stops `H23`):** Irreversibly erasing one bit of entropy in a thermal bath at temperature $T$ dissipates at least $k_B T \ln 2$ joules ($\approx 2.87 \times 10^{-21}\text{ J}$ at $300\text{ K}$). Reversible refinement (`H23`) can drive mixing dissipation towards zero, but every genuine irreversible collapse of hypothesis volume pays the Landauer floor.
4. **Wall 4 — Gödel / Lawvere Self-Reference Wall (stops dissolving the observer–environment cut):** Any consistent formal system expressive enough to encode arithmetic cannot decide its own complete consistency or absorb its own external verifier without contradiction (Lawvere's fixed-point theorem). Hone's neuro-algebraic loop (`H13`) and active experimental probes (`H18`) must retain an external verifier/world boundary rather than pretending self-certification closes the loop completely.

---

### A.4 Layer 6 — Exact Diminishing-Returns Stop Sign

Asking *why* once more past Layer 5—*"Why obey the Second Law, why accept uncomputability, why separate observer from world?"*—crosses out of falsifiable engineering into tautology or unfalsifiable metaphysics. We therefore record an explicit **stop sign at Layer 6**:

| Layer | Question Turned On | New Hypotheses | Buildable Primitives | Dominant Limit Hit | Marginal Engineering Gain | Verdict |
| :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| **Layer 1** | 2026 dense Transformer defaults | `H1–H7` | `7` | Memory bandwidth, radial gauge, uniform depth | **Huge (`10×–100×` bytes/FLOPs/J)** — immediate Scale-1/2 build | **BUILD NOW** |
| **Layer 2** | Hone's own Layer-1 fresh defaults | `H8–H14` | `7` | $O(T^2)$, $O(N^2)$, $O(d^2)$, $O(L)$, open-loop tools | **Large (asymptotic order drops)** — Scale-1/2 ablation ladder | **BUILD NOW** |
| **Layer 3** | Layer-2 manifold, point-state & CMOS defaults | `H15–H19` | `5` | Fixed curvature/point state, passive sampling, CMOS | **High (`log` active probes, mixed geometry, analog/digital split)** | **HORIZON (Scale-3/4)** |
| **Layer 4** | Layer-3 fixed basis, raw input & static codec | `H20–H22` | `3` | Basis stall, sensory nuisance entropy, static grammar | **Moderate–High (task-adaptive basis, Blackwell/MDL ceiling)** | **HORIZON (Scale-4)** |
| **Layer 5** | Irreversible bit erasure in computation | `H23` + 4 Walls | `1` | Landauer $k_B T \ln 2$, Rice/Kolmogorov, Shannon $R(D)$, Gödel/Lawvere | **Asymptotic physical floor (`J / bit collapsed`)** | **PHYSICAL FLOOR** |
| **Layer 6** | The four physical & mathematical walls | `None` | `0` | Tautology / unfalsifiable metaphysics | **Zero buildable primitives** | **STOP PEELING** |

The marginal yield sequence $(7, 7, 5, 3, 1, 0)$ is monotonically non-increasing, sums to exactly `23` falsifiable hypotheses, and hits zero identically at Layer 6 and every deeper stratum ($k \ge 6$).

---

### A.5 Pre-Registered Deep-Horizon Hypotheses (`H15–H23`), Matched Nulls, and Kill Gates

All Layer 3–5 hypotheses inherit the identical multi-seed, iso-resource, Holm–Bonferroni ($\alpha_{\mathrm{FWER}} = 0.05$) discipline of Section 3 and are gated behind Scale-1/Scale-2 core survival (no GPU budget is spent on `H15–H23` until the Scale-1 core clears its gates, though Scale-0 exact algebraic invariants are already machine-checked).

| ID | Mechanism | Primary Falsifiable Prediction | Matched Baseline & Mechanism-Specific Null Control | Pre-Committed Kill Gate (`Gate H*`) | Promotion Criterion |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **H15** | Dynamic-Rank Mixed-Curvature Fibre Bundles | On-demand rank allocation across $\mathbb{H}^k \times S^m \times \mathcal{S}_{\mathrm{symp}}^{2r} \times \mathcal{D}$ outperforms fixed-dimension single-curvature $\mathbb{R}^D$ / $S^{D-1}$ cores at matched active rank on mixed hierarchical + geometric tasks. | Iso-active-rank Euclidean & single-sphere $S^{D-1}$ Hone cores + **Static Equal-Split Fibre Null** (fixed rank allocation across all inputs). | **Kill** if dynamic mixed-curvature routing adds $> 10\%$ latency overhead OR fails to beat single-sphere and static-split nulls by $\ge +2.5\text{ pp}$ on hierarchical/symplectic suites. | $\ge +4.0\text{ pp}$ accuracy on mixed-geometry benchmarks at $\le 0.75\times$ mean active rank vs fixed-dim sphere and static-split null ($p_{\mathrm{Holm}} < 0.05$). |
| **H16** | Set-Valued / Multi-Modal Distributional Refinement | Maintaining an $m$-branch feasible set $\mathcal{U}_k$ with negative-curvature splitting cuts silent hallucination and calibrates geometric uncertainty volume better than single-point $x^*$ refinement. | Point-state Hone core + **Independent Multi-Seed Ensemble Null** (matched $m \times$ compute with independent uncoupled runs and no mode-splitting rule). | **Kill** if set-valued refinement fails to beat independent ensemble null on selective-prediction AUROC / ECE OR costs $> 1.5\times$ FLOPs vs matched $m$-member ensemble. | $\ge +5\text{ pp}$ selective accuracy at $95\%$ coverage AND strictly monotonic volume contraction on $\ge 95\%$ constraint-augmented trajectories vs independent ensemble null ($p_{\mathrm{Holm}} < 0.05$). |
| **H17** | Runtime Pareto-Front Conditioning | A single checkpoint conditioned on $(\beta_{\mathrm{compute}}, \beta_{\mathrm{bits}}, \beta_{\mathrm{risk}})$ matches or beats dedicated per-budget models across the accuracy–energy–rigour frontier with strictly monotone resource response. | Suite of 5 separately trained budget-specific checkpoints + **Post-Hoc Thresholding Null** (single unconditioned checkpoint sweeping only halting $\tau$). | **Kill** if conditional checkpoint exhibits non-monotone resource inversion ($> 5\%$ price pairs) OR trails dedicated per-budget checkpoints by $> 1.5\text{ pp}$ hypervolume. | Dominates post-hoc thresholding null by $\ge +3\%$ Pareto hypervolume and stays within $\le 0.5\text{ pp}$ of dedicated checkpoints at $1/5\times$ storage with $\ge 99\%$ monotone response. |
| **H18** | Closed-Loop Active Experimental Refinement | Information-gain verifier/counterfactual probes shrink ambiguity in $O(\log(1/\varepsilon))$ queries vs passive inference and random probes on under-specified code/proof debugging tasks. | Passive Hone core + **Random-Probe Null** (identical number of verifier/test calls chosen uniformly at random from legal probes). | **Kill** if active bisection needs $> 0.75\times$ as many probes as random-probe null to reach target accuracy OR fails empirical sub-linear probe scaling. | $\ge 2.5\times$ fewer verifier queries than random-probe null to reach $95\%$ resolution, fitting $O(\log(1/\varepsilon))$ empirical scaling ($p_{\mathrm{Holm}} < 0.05$). |
| **H19** | Thermodynamics-Native Analog / Digital Split | Running unitary butterfly $T_\theta$ under realistic analog/photonic/stochastic noise ($4\text{–}6\text{ bit}$ ENOB) with crisp digital $\Pi_{\mathcal{C}}$ retains accuracy while cutting projected/measured mixing energy $\ge 5\times$. | All-digital INT4/ternary CMOS baseline + **All-Analog Unprojected Null** (analog $T_\theta$ without crisp digital $\Pi_{\mathcal{C}}$). | **Kill** if realistic $5$-bit analog noise degrades accuracy $> 2\text{ pp}$ even with digital $\Pi_{\mathcal{C}}$, OR if analog-digital boundary DAC/ADC overhead erases $> 70\%$ of energy gain. | Within $\le 1.0\text{ pp}$ of all-digital core at $\le 5\text{-bit}$ analog mixing ENOB, beating all-analog null by $\ge +10\text{ pp}$ constraint satisfaction with verified net $\ge 5\times$ system energy gain. |
| **H20** | Stall-Triggered Reflexive Basis / Symmetry Discovery | Triggering bounded Levin search over orthogonal/quotient basis folds $\phi$ upon contraction stall ($\rho_k \to 1$) recovers convergence on out-of-distribution rotated/permuted problems. | Static-basis Hone core + **Random-Restart Perturbation Null** (identical extra compute spent on random Gaussian restarts on stall). | **Kill** if stall-triggered basis fold fails to unstick $\ge 30\%$ of stalled OOD instances OR fails to beat random-restart null at matched extra compute. | Unsticks $\ge 50\%$ of OOD stalled trajectories within bounded Levin budget $B$, beating random-restart null by $\ge +8\text{ pp}$ solved rate with zero regression on non-stalled inputs ($p_{\mathrm{Holm}} < 0.05$). |
| **H21** | Decision-Quotient / Blackwell-Sufficient Compression | Filtering sensory inputs to decision-sufficient statistics $S(X)$ before refinement cuts input bandwidth and FLOPs $\ge 3\times$ with zero downstream decision/verifier loss. | Raw-input Hone core + **Reconstruction-Autoencoder Bottleneck Null** (matched bottleneck bit-rate trained for MSE/token reconstruction instead of decision sufficiency). | **Kill** if Blackwell bottleneck drops downstream decision accuracy $> 1.0\text{ pp}$ vs raw input OR fails to beat matched-bit reconstruction bottleneck by $\ge +3.0\text{ pp}$. | $\ge 3\times$ lower sensory bit-rate with $\le 0.3\text{ pp}$ decision-risk delta vs raw input and $\ge +5.0\text{ pp}$ decision accuracy over matched-bit reconstruction null ($p_{\mathrm{Holm}} < 0.05$). |
| **H22** | Dyadic Co-Evolving Operator / Concept Codebooks | Incremental MDL-gated macro/concept codebook induction ($C_{\mathrm{dict}} < m\cdot\Delta_{\mathrm{bits}}$) cuts token length and per-task latency $\ge 25\%$ on evolving local repositories with exact lossless roundtrip. | Frozen static BPE codec + **Frequency-Only Merge Null** (merging top-frequency $n$-grams without strict MDL gain gate or lossless roundtrip verification). | **Kill** if lossless roundtrip fails on a single test sample (`0` tolerance) OR co-evolving codec fails to cut effective sequence length $\ge 15\%$ with non-inferior downstream accuracy. | $100\%$ exact lossless expand/compress roundtrip, $\ge 25\%$ sequence-length and latency drop on evolving local repos, and $\ge +2\text{ pp}$ accuracy vs frequency-only merge null. |
| **H23** | Landauer-Optimal Reversible Refinement | Separating reversible bijective mixing (`0` erased bits) from measured dissipative collapse steps (`H13`/`H16`) lowers measured `J / bit collapsed` by $\ge 2\times$ (digital adiabatic/reversible sim) and $\ge 10\times$ (hardware-projected) vs irreversible baselines. | Standard irreversible dense & Hone baselines + **Uncontrolled Irreversible Damping Null** (matched accuracy using dissipative non-bijective contractions at every step). | **Kill** if reversible mixing architecture degrades accuracy $> 1.5\text{ pp}$ vs irreversible Hone core OR fails to cut erased-bit count per solved task by $\ge 3\times$. | $\ge 5\times$ reduction in irreversibly erased Shannon bits per solved task (verified by exact bit-erasure accounting) and $\ge 2\times$ lower measured energy per collapsed bit vs irreversible null. |

---

### A.6 Honest Prior-Art Attribution for Layers 3–5 (`N0` / `N1` / `N2`)

Every underlying theorem and hardware concept in Layers 3–5 starts at **`N0` (classical foundations)**:
- **Mixed-Curvature & Symplectic Geometry (`H15`):** Gu et al. (2019) product-of-constant-curvature spaces $\mathbb{H} \times S \times \mathbb{E}$, Hamiltonian/symplectic neural integrators (`N0`).
- **Set-Valued Uncertainty & Conformal / Polytope Inference (`H16`):** Vovk et al. conformal prediction, interval/zonotope abstract interpretation (`N0`).
- **Primal-Dual Pareto Conditioning & Active Bisection (`H17`, `H18`):** Lagrangian scalarisation and revealed-preference comparative statics (`N0`); generalised binary search / query-by-committee active learning (`N0`).
- **Photonic / Analog Unitary Meshes (`H19`):** Reck et al. (1994) and Clements et al. (2016) Mach–Zehnder interferometer decompositions of $U(N)$ (`N0`).
- **Reflexive Search, Blackwell Sufficiency, Grammar MDL & Reversible Physics (`H20–H23`, Walls 1–4):** Levin universal search (`1973`), Rice (`1953`), Kolmogorov (`1965`), Blackwell (`1951`) comparison of experiments, Shannon (`1959`) rate-distortion, Wolff/Nevill-Manning grammar induction (`N0`), Landauer (`1961`) & Bennett (`1973`) reversible computation, Gödel (`1931`) & Lawvere (`1969`) diagonal fixed-point theorem (`N0`).

As in Section 5, **`N2`** is reserved strictly for newly verified end-to-end structural compositions or formal obstructions that survive adversarial multi-basis falsification.

---

### A.7 Machine-Checked Formal Extension (`lean/HoneCore/BedrockHorizon.lean`)

To keep Scale-0 formal coverage synchronous with Addendum A, `lean/HoneCore/BedrockHorizon.lean` adds **35** additional Pure-`Init` Lean `4.36.0` theorems (bringing total `HoneCore` from `68` to **`103 / 103` literal-`[]`-axiom theorems**, verified by `VerifyAxioms.lean` and `leanchecker --fresh HoneCore RC=0`):

| Lean Module | Hypotheses Covered | Theorems (`[]` Axioms) | Core Certified Invariants |
| :--- | :--- | :---: | :--- |
| `HoneCore/BedrockHorizon.lean` | `H15–H23` + Layer 6 | `35` | Dynamic fibre capacity split, exact rational hyperbolic Lorentz boost invariance & symplectic 2-form shear/Cayley preservation (`H15`); nested feasible-set width contraction & symmetric mode-split barycentre/variance (`H16`); primal-dual Pareto monotonicity & higher-price non-increasing-cost comparative statics (`H17`); exact $2^n$ active bisection volume contraction, strict drop & $n+1 \le 2^n$ (`H18`); cascaded MZI unitary norm preservation & digital projector non-amplification (`H19`); stall/contraction exclusion, bidirectional Cayley basis-fold contraction invariance & Wall-1 bounded Levin search (`H20`); Blackwell sufficient-statistic risk invariance & post-processing optimality monotonicity (`H21`); dyadic codebook MDL balance, strict compression win & lossless roundtrip (`H22`); bijective zero-erasure injectivity, zero reversible Landauer floor, Wall-3 strictly positive collapse energy & trajectory additivity (`H23`); Layer 1–5 buildability, monotone non-increasing yield, exact total `23`, and exact zero at $k \ge 6$ (Layer 6). |
| **Cumulative Total (`HoneCore`)** | **`H1–H23` + Layer 6** | **`103 / 103`** | **Zero `sorry`, zero custom axioms, literally `[]` axioms, `leanchecker --fresh RC=0`.** |

---

## Addendum B (2026-12-11): Scope of the Formal Core (No Change to Hypotheses, Gates or Nulls)

**Pre-Addendum-B Sealed Digest (everything above this heading, verbatim):**  
`sha256: 5d2dd1b886daf349f674a689e7c87aea8af093605dce8e85440a7a7a5c66fee7`

This addendum corrects and narrows statements about the Lean formal core made in Section 6 and Addendum A. It was written after the single-seed pilot runs reported in pull request #4 existed. It changes no hypothesis, prediction, baseline, null control, kill gate or promotion criterion; Sections 1–7 and Addendum A stand as sealed.

### B.1 Coverage of `H1` and `H4`

Section 6 says that "the algebraic foundations of all fourteen hypotheses (`H1–H14`) are formalised", and its total row reads `H1–H14`. No theorem in `lean/HoneCore/` concerns `H1` (decoupled addressable memory) or `H4` (continuous latent refinement buffer): the module table in Section 6 lists `H2`, `H3`, `H5`, `H6`, `H7` and `H8–H14`. Read together with Addendum A, the formal core covers identities used by 21 of the 23 hypotheses. `H1` and `H4` are empirical claims with no formal component.

### B.2 What the Theorems Establish

The theorems are identities and inequalities over $\mathbb{Z}$ and $\mathbb{N}$, stated for two- and four-coordinate integer vectors, $2 \times 2$ integer matrices, and sequences and lists of naturals; a few (under `H10` and `H21–H23`) are stated for arbitrary types with explicit hypotheses. Most are the cleared-denominator form of one algebraic step that the corresponding mechanism relies on. They establish that this algebra is free of contradiction. They do not model the neural operator $T_\theta$, floating-point arithmetic, training, or any quantity measured under Section 3, and no kill gate or promotion criterion can be discharged by them.

Theorem names follow the mechanism they support, not the full classical result. For example, `banach_halting_envelope` is the geometric-series bound used inside the Banach argument; it is not a fixed-point theorem.

### B.3 The Four Walls and Layer 6

The four walls of A.3 (Kolmogorov/Rice, Shannon rate-distortion and no-free-lunch, the Second Law and Landauer's bound, Gödel/Lawvere) are cited results. None of them is formalised in `lean/HoneCore/`. The lemmas associated with them are arithmetic consequences that take the relevant bound as a hypothesis: `dissipative_landauer_energy_pos` assumes the Landauer inequality and concludes that the energy is positive; `bounded_levin_budget_bound` states that $n \cdot c \le B$ and $1 \le c$ give $n \le B$.

`layerPrimitiveCount` is a table of the counts given in A.4 (`7, 7, 5, 3, 1`, then `0`). The Layer-6 theorems check the arithmetic of that table: its entries sum to `23`, it is non-increasing, and it is zero from Layer 6 on. That no falsifiable, buildable primitive exists beyond Layer 5 is the authors' judgement as argued in A.4. It is not a theorem.

### B.4 Counting and Auditing

"`103 / 103`" counts the theorems listed by name in `lean/VerifyAxioms.lean`. `lean/AuditAll.lean` audits without a list: at the commit that adds this addendum it finds `357` declarations across `8` `HoneCore` modules (`228` of them theorems, counting helper lemmas and compiler-generated ones), none depending on any axiom, with every module importing only `Init` and other `HoneCore` modules. Both checks run in CI.

### B.5 Seal Ledger

From this addendum on, each seal of this file is recorded in `docs/SEALS.json` as a byte length and SHA-256 of the leading part of the file, and `tools/verify_seal.py --strict` runs in CI. An edit inside sealed text, or text appended without a ledger entry, fails that check.
