# Exact $S^3$ Sphere-Covering Bounds, Gosset $E_8$ Footprint Accounting, and Iso-Byte `Hone-0 v2` Gap Diagnosis

Evaluating a spherical codebook on a fixed sample of vectors measures empirical alignment on that sample rather than worst-case covering across the sphere. For the `48`-direction $F_4 = \hat{D}_4 \cup \hat{D}_4^*$ codebook on $S^3$ (`24` minimal $D_4$ roots $(\pm 1, \pm 1, 0, 0)/\sqrt{2}$, `8` coordinate axes, and `16` hypercube corners $(\pm \frac{1}{2})^4$, `1.3962 bpw`), a `424`-point sample previously suggested a minimum squared cosine near `0.81`. That figure does not hold globally: the explicit rational direction $x = (2, 1, 1, 0)/\sqrt{6} \in S^3$ has $\max_{v \in \hat{D}_4 \cup \hat{D}_4^*} (x^\top v)^2 = 3/4 = 0.75$, and the Pell convergent $x = (239, 99, 99, 41)/\sqrt{78404}$ drops further to $28561/39202 \approx 0.72855977$.

This study pairs a machine-checked Pure-`Init` Lean `4.36.0` proof (`lean/HoneCore/SphereCoveringS3.lean`, `13` new literal-`[]`-axiom theorems lifting `HoneCore` from `103/103` to `116/116` zero-axiom theorems) with a deterministic Python exact-arithmetic and dual-polytope oracle (`s3_covering_and_e8_oracle.py`) and a small-scale 3-seed CPU PyTorch language-modelling ablation (`hone0_v2_cpu_ablation.py`) that motivates four testable hypotheses (`M1`–`M4`) for the preregistered Scale-2 `Hone-0 v2` run within its existing byte budget.

---

## 1. Exact Global Minimax Covering on $S^3$ and Minimum-Bit Enrichments

By signed-permutation Weyl symmetry $W(B_4) \subset W(F_4)$, every $x \in S^3$ maps into the sorted non-negative chamber $y_1 \ge y_2 \ge y_3 \ge y_4 \ge 0$, where $\max_{v \in \hat{D}_4 \cup \hat{D}_4^*} (x^\top v)^2 = \max\!\big(\frac{1}{2}(y_1+y_2)^2,\, y_1^2,\, \frac{1}{4}(y_1+y_2+y_3+y_4)^2\big) / \|y\|_2^2$. `f4_chamber_exact_minimax_universal` proves over $\mathbb{N}$ with literally `[]` axioms that $12\,\mu_{48}(y)\,\|y\|_2^2 \le 4\,\mu_{48}(y)^2 + \|y\|_2^4$, establishing the exact global minimax covering constant across all `288` dual facets of $F_4$:
$$\min_{x \in S^3} \max_{v \in \hat{D}_4 \cup \hat{D}_4^*} (x^\top v)^2 = \frac{3 + 2\sqrt{2}}{8} \approx 0.7285533906,$$
attained on two $W(B_4)$-orbits (`192 + 96 = 288` Voronoi deep holes): $\frac{1}{4}(\pm(2+\sqrt{2}), \pm\sqrt{2}, \pm\sqrt{2}, \pm(2-\sqrt{2}))$ and $\frac{1}{4}(\pm 2\sqrt{2}, \pm 2, \pm 2, 0)$.

Information-theoretic spherical-cap volume $p_{\mathrm{cap}}(\gamma) = \frac{1}{\pi}(\arccos\sqrt{\gamma} - \sqrt{\gamma(1-\gamma)})$ and Schläfli's 3-sphere regular-tetrahedron covering density bound (Coxeter-Few-Rogers) pin down the minimum cardinality required to clear `0.81` and `0.85` globally on $S^3$:

| Codebook / Bound on $S^3$ | $\|\mathcal{C}\|$ (Pairs) | Rate (`bpw`) | Exact Global $\min_{x \in S^3} \max_v (x^\top v)^2$ | Dual Facets | Status vs `0.81` / `0.85` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| $D_4$ Shell 1 (or $D_4^*$ alone) | `24` (`12`) | `1.1462` | $1/2 = 0.5000000000$ | `96` | Fails both |
| $F_4 = \hat{D}_4 \cup \hat{D}_4^*$ | `48` (`24`) | `1.3962` | $(3 + 2\sqrt{2})/8 \approx 0.7285533906$ | `288` | Leaves $\ge 10.28\%$ of $S^3$ below `0.81` |
| Cap-volume lower bound (`>= 0.81`) | `>= 53.50` | `>= 1.4353` | `0.8100000000` (necessary) | — | Proves no `48`-vector code can clear `0.81` |
| Coxeter-simplex lower bound (`>= 0.81`) | `>= 77.54` (`39`) | `>= 1.5692` | `0.8100000000` (necessary) | — | Projective ternary (`80`) reaches `0.7438` |
| Coxeter-simplex lower bound (`>= 0.85`) | `>= 111.77` (`56`) | `>= 1.7011` | `0.8500000000` (necessary) | — | Universal `0.85` floor (`>= 112` antipodal) |
| **Regular `600`-cell ($2I \subset S^3$)** | **`120` (`60`)** | **`1.7267`** | **$(7 + 3\sqrt{5})/16 \approx 0.8567627458$** | **`600`** | **Clears `0.85`; `120.00/120` (`100.0%`) Coxeter optimal** |
| **`600`-cell `+ 8` dual `120`-cell holes** | **`128` (`64`)** | **`1.7500`** | **$(7 + 3\sqrt{5})/16 \approx 0.8567627458$** | **`668`** | **Byte-clean `7b` direction (`+ 1b` $\chi_4$ gain = `2.00 bpw`, `1 KiB` L1 LUT)** |
| Nested $D_4$ Shells $1 \cup 2 \cup 3$ | `144` (`72`) | `1.7925` | $\frac{1}{2(11+\sqrt{2}-4\sqrt{3}-2\sqrt{6})} \approx 0.8517439977$ | `768` | Pure quadratic-radical lattice code clearing `0.85` |

Because every facet of the dual `120`-cell is a regular spherical tetrahedron, the `120`-vertex `600`-cell (`11`-design) saturates the universal Coxeter-Few-Rogers 3-sphere simplex covering bound with zero slack (`120.00` required for $(7+3\sqrt{5})/16$, `120` used). Appending `4` antipodal pairs of dual `120`-cell deep holes fills `7` bits (`128` directions) cleanly; pairing with a `1`-bit two-level $\chi_4$ radial gain (`{1.3561, 2.4300}`) yields a `1`-byte-per-4D (`2.0000 bpw`, `1 KiB` L1D-resident) quantiser that cuts `1024`-D spherical row MSE by `-44.84%` relative to `Hone-0` deadzone ternary (`0.105808` vs `0.191807`) and `-10.18%` relative to `2`-bit scalar Lloyd-Max (`0.117793`).

---

## 2. Exact Gosset $E_8$ Shaping & Scale-2 `67,571 B` Byte-Footprint Audit

- **Equal-Rate vs Rate-Increment Decomposition:** $G(E_8) = \frac{929}{12960}$ and $G(\mathbb{Z}^8) = \frac{1}{12} = \frac{1080}{12960}$ give an exact equal-rate granular MSE ratio of $929/1080 = 0.860185\dots$ (**`-13.981481%`**). Multiplying by the $\log_2 3 \to 2.00\text{ bpw}$ high-rate factor $2^{-2(2 - \log_2 3)} = 9/16 = 0.5625$ (`-43.75%` from rate alone) gives $929/1920 = 0.483854\dots$ (**`-51.614583%`**). On finite-rate `1024`-D unit-sphere rows, the exact `65,536`-point $E_8$ spherical ball (`2.0000` code `bpw`) achieves `MSE = 0.093631` vs `Hone-0` ternary `0.191807` (**`-51.18%`**, `-20.51%` vs scalar `Q2`).
- **Exact Scale-2 Byte Accounting (`hone0_scale2_exact_byte_footprints`):** Scale-2 `Hone-0` (`122,159,104` quantised weights: `61,734,912` shared 6-block core [`50.54%`], `60,162,048` associative memory [`49.25%`], `262,144` Woodbury context [`0.21%`]) spans **`119,744` quantised rows**, so true FP32 row scales occupy `119,744 x 4 B = 478,976 B`. In `5`-trit-per-byte row packing (`24,978,368 B` = `23.821 MiB` core), `sum(r * ceil(c / 5))` equals `24,499,392 B` against ideal `ceil(W / 5) = 24,431,821 B`, leaving **`67,571 B` (`65.99 KiB`) of `5`-trit row-tail padding waste** on column widths `{896, 1024, 2496}` not divisible by `5`. Because every Scale-2 column width `{64, 896, 1024, 2496}` divides `4` and `8`, true unpadded `2.00 bpw` $D_4 / E_8$ occupies **`31,018,752 B` (`29.582 MiB`)** for the core and **`35,485,584 B` (`33.842 MiB`)** with `4`-bit embeddings and `239,760 B` auxiliary parameters (whereas carrying over the `546,547 B` `5`-trit scale-plus-waste envelope produced the `31,086,323 B` / `29.646 MiB` and `35,553,155 B` / `33.906 MiB` estimates).

---

## 3. Hypotheses for the Scale-2 `+25.15%..+28.32%` LM Perplexity Gap & Small-Scale CPU Ablation (`Hone-0 v2`)

Four candidate mechanisms are proposed as hypotheses to test in the preregistered Scale-2 run (§4). Three distinct levels of evidence are kept separate below: (a) an **exact single-target identity** on Suite B, (b) a **numerical illustration on a global-expectation surrogate**, and (c) a **small bundled CPU ablation** (`V = 512`, `160` steps, in-repo prose) — none of which establishes on its own that these four factors account for the full Scale-2 WikiText-103 / FineWeb-Edu gap:

1. **M1 (Hypothesis — Output-Sphere Logit-Temperature & Channel-Anisotropy Lockout):** `out_norm = SphereRMSNorm(learnable_scale=False)` freezes pre-head hidden norms at $\|h\|_2 = \sqrt{d}$ (`rms = 1.0`) with zero learnable parameters while tying `lm_head` to `tok_emb` (`init std = 0.02`, AdamW `weight_decay = 0.1`), which may starve Zipfian logit dynamic range across an `8,192`-token vocabulary.
2. **M2 (Single-Target Identity, Surrogate Illustration, and Multi-Token LM Hypothesis):**
   - *Exact single-target identity:* on single-target Suite-B examples (`seq_valid = 1`), $p_{\mathrm{err},it^*} \equiv \bar{p}_i$ identically, so $w \equiv 1.0$ and surprise reweighting is a no-op on Suite B.
   - *Surrogate numerical illustration (not an exact proof for the implemented loss):* `illustrate_h5_surrogate_fixed_point` in `hone0_v2_cpu_ablation.py` iterates $q \propto P \cdot \max(0.1, 1 + \alpha((1 - q) - \bar{p}))$ using a single global expectation $\bar{p}$ and fixed weighted targets, shifting unweighted CE on a `V = 8,192` Zipfian toy. Because the implemented training loss (`compute_lm_loss`) centres each sequence and renormalises after clipping with weights detached, this toy fixed point is a numerical illustration for the surrogate rather than an exact Bayes-optimum proof for the implemented rule.
   - *Scale-2 hypothesis:* turning off surprise reweighting (`alpha = 0.0`) on multi-token LM sequences tests whether the implemented per-sequence detached reweighting contributes to the Scale-2 LM perplexity gap (in the small CPU ablation below, moving from `M1` to `M1 + M2` accounts for `3.24` percentage points of gap closure, from `80.26%` to `83.50%`).
3. **M3 (Hypothesis — Deadzone-Ternary Zeroing and Unscaled Identity STE):** `0.7 * mean(|w|)` ternary quantisation zeroes `42.27%` of shared-core coordinates while passing an unscaled identity backward Jacobian; replacing deadzone ternary on active core weights with `2.00 bpw` `600-cell+8` shape-gain quantisation and tangent-scale STE is proposed to test directional-rank recovery at Scale-2.
4. **M4 (Hypothesis — Core-vs-Memory Bit Allocation & Iso-Byte L3 Budget):** `49.25%` (`60.16M`) of Scale-2 quantised weights reside in static associative memory receiving `1.8%` learned router weight (`route_mem_w = 0.018`), pitting `61.73M` ternary core weights against `124.7M` unique BF16 baseline weights. Setting `memory_subkeys = 180` (`M = 32,400` ternary slots) funds `2.00 bpw` `600-cell+8` quantisation across all `61,997,056` active core and Woodbury weights while reducing total core+memory footprint to **`21,966,976 B` (`20.949 MiB < 23.821 MiB < 24 MiB L3`)** (exact byte arithmetic).

### Small-Scale 3-Seed CPU Paired Ablation (`seeds = {42, 137, 2026}`, Pinned Corpus Fixture `corpus_fixture.txt`, `V = 512` — Motivating Evidence Only)

Tokenisation runs strictly against the checked-in immutable fixture `studies/s3_covering_and_hone0_v2/corpus_fixture.txt` (SHA-256 `a46d66f4cf785230f30edb347e890701ace65d011b26b56524e3fd229484e476`, recorded in `hone0_v2_ablation_results.json`) so doc edits on other branches do not shift token counts.

| Arm (`160` steps/seed, `70,340` train / `12,921` held-out tokens) | Core + Mem Bytes | Held-Out Mean PPL (`± std`) | Per-Seed PPL (`42 / 137 / 2026`) | Gap Closed vs Dense BF16 |
| :--- | :---: | :---: | :---: | :---: |
| `1_dense_bf16_matched_baseline` (`4` unique layers) | `376,832 B` | `12.6887 ± 0.2103` | `12.8347 / 12.8402 / 12.3913` | `100.00%` (reference) |
| `2_hone0_current_1p67bpw` (`locked out_norm, alpha=1.0, 50:50 mem`) | `37,888 B` | `16.8603 ± 0.0321` | `16.8804 / 16.8150 / 16.8855` | `0.00%` (`+32.88%` PPL gap) |
| `3_hone0_plus_M1_out_gain` (`unlock per-channel output gain`) | `38,144 B` | `13.5120 ± 0.1540` | `13.5328 / 13.3138 / 13.6893` | `80.26%` |
| `4_hone0_plus_M1_M2_proper_ce` (`+ alpha=0.0 proper LM scoring`) | `38,144 B` | `13.3770 ± 0.1799` | `13.3688 / 13.1610 / 13.6013` | `83.50%` |
| `5_hone0_v2_2bpw_core_fullmem` (`+ 2.00 bpw 600-cell+8 core + tangent STE`) | `41,984 B` | `13.0850 ± 0.1080` | `13.1959 / 13.1204 / 12.9387` | `90.50%` |
| **`6_hone0_v2_isobyte_reallocated` (`-4,096 B` <= `Hone-0`, half static mem)** | **`33,792 B`** | **`13.1073 ± 0.0890`** | **`13.2323 / 13.0569 / 13.0327`** | **`89.97%` (`-10.81%` bytes)** |

---

## 4. Preregistered Scale-2 3-Seed Falsification Gate

- **Protocol:** `seeds = {42, 137, 2026}`, `1,800` steps $\times$ `65,536` tokens/step (`117,964,800` tokens/seed) on WikiText-103 and FineWeb-Edu, comparing tuned `12`-layer dense BF16 `BaselineTransformer`, current `Hone-0` (`24,978,368 B` = `23.821 MiB`), and **Iso-Byte L3-Resident `Hone-0 v2`** (`S = 180`, `M = 32,400` ternary memory slots + `2.00 bpw` `600-cell+8` active core+Woodbury + learnable per-channel `out_norm` gain + proper LM cross-entropy + tangent-scale STE = `21,966,976 B` / `20.949 MiB < 24 MiB L3`).
- **Kill Gate:** Falsified if 3-seed mean held-out perplexity gap closure $(\mathrm{PPL}_{\mathrm{Hone0}} - \mathrm{PPL}_{\mathrm{Hone0v2}}) / (\mathrm{PPL}_{\mathrm{Hone0}} - \mathrm{PPL}_{\mathrm{BF16}}) < 40.0\%$ on either WikiText-103 or FineWeb-Edu, or if Suite-B exact-sequence reasoning accuracy regresses by more than `1.0` percentage point.

---

## 5. Reproduction

```bash
# 1. Pure-Init Lean 4.36.0 zero-axiom proof & independent kernel replay (116/116 literal [] axioms)
cd lean && LEAN_NUM_THREADS=1 lake build && LEAN_NUM_THREADS=1 lake env lean VerifyAxioms.lean && LEAN_NUM_THREADS=1 lake env leanchecker --fresh HoneCore

# 2. Exact S^3 covering & Scale-2 byte-footprint oracle (3-mode bit-identical SHA-256)
python3 -I -B studies/s3_covering_and_hone0_v2/s3_covering_and_e8_oracle.py
python3 -I -O -B studies/s3_covering_and_hone0_v2/s3_covering_and_e8_oracle.py
python3 -I -B -W error studies/s3_covering_and_hone0_v2/s3_covering_and_e8_oracle.py

# 3. 3-seed CPU root-cause diagnosis & iso-byte Hone-0 v2 ablation
python3 -I -B studies/s3_covering_and_hone0_v2/hone0_v2_cpu_ablation.py --fast-selfcheck
python3 -I -B studies/s3_covering_and_hone0_v2/hone0_v2_cpu_ablation.py --steps 160
```
