# Braided MLA Latent Absorption, RoPE Non-Commutativity Obstruction, and Projective Online-Softmax Invariance

Multi-Head Latent Attention (MLA) compresses the key-value cache by absorbing the key up-projection $W_{UK}$ directly into the query vector, Rotary Position Embedding (RoPE) encodes relative token displacement through position-indexed $SO(2)$ blocks $R_t$, and Flash online softmax merges attention tiles in streaming SRAM via exponential log-max rescaling. Each mechanism is algebraically exact on its own domain, yet chaining post-projection RoPE onto an anisotropic latent up-projection while rescaling split-K softmax accumulators asymmetrically breaks both low-rank absorption and tile-order invariance. This directory proves the exact closed-form interference identities and the Decoupled-RoPE + Homogeneous Projective Monoid cure over $\mathbb{Q}$ and in Lean `4.36.0`'s bare `Init` kernel (`packages: []`, `warningAsError = true`, `106/106` public theorems and `116/116` total user theorems at **literal `[]` axioms**, replayed cold with `leanchecker --fresh`).

## 1. Exact RoPE-MLA Non-Commutativity Law and Decoupled Subspace Factorization

Without rotary phase insertion, low-rank latent projection $k = W_{UK} c$ transfers cleanly onto the query side across arbitrary head dimension (`mla_rank1_absorption_list_law`, `mla_rank2_absorption_list_law`: $\langle q, W_{UK} c \rangle = \langle W_{UK}^\top q, c \rangle$, certified at `217/20` with `0` defect on the canonical $4 \to 1$ witness `mla_canonical_witness_217_20`). Every rational $SO(2, \mathbb{Q})$ rotary block admits the exact Cayley parameterization (`cayley_pythagorean_identity`, `rotary_orthogonality_gram_identity`, `rotary_relative_phase_composition`)

$$R(p, q) = \frac{1}{q^2 + p^2}\begin{pmatrix} q^2 - p^2 & -2 p q \\ 2 p q & q^2 - p^2 \end{pmatrix}, \qquad (q^2 - p^2)^2 + (2 p q)^2 = (q^2 + p^2)^2.$$

When $R(\alpha, \beta) = \begin{pmatrix} \alpha & -\beta \\ \beta & \alpha \end{pmatrix}$ is applied *after* a $2 \times 2$ block $W = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$ of $W_{UK}$, the scalar component $\alpha I_2$ commutes while the skew generator isolates the non-conformal part of $W$ (`rope_commutator_closed_form`, `rope_commutator_frob_sq_identity`):

$$[R(\alpha, \beta), W] = \beta \begin{pmatrix} -(b + c) & a - d \\ a - d & b + c \end{pmatrix}, \qquad \bigl\|[R(\alpha, \beta), W]\bigr\|_F^2 = 2 \beta^2 \bigl((a - d)^2 + (b + c)^2\bigr).$$

Consequently, for any nontrivial rotary angle $\beta \neq 0$, $[R(\alpha, \beta), W] = 0$ holds **if and only if** $a = d$ and $b + c = 0$ (`rope_commutes_iff_conformal_similitude` — i.e., $W$ is a conformal rotation-dilation). Any anisotropic diagonal up-projection $W = \mathrm{diag}(a, d)$ with $a \neq d$ strictly fails to commute (`rope_anisotropic_diag_strict_noncommutation`; canonical witness $R(1/2) = \frac{1}{5}\begin{pmatrix} 3 & -4 \\ 4 & 3 \end{pmatrix}$ against $\mathrm{diag}(2, 1)$ gives $\|[R, W]\|_F^2 = 32/25 > 0$, `rope_mla_canonical_witness_32_25`), leaving the effective kernel $W_{UK}^\top R_t^\top R_s$ explicitly dependent on the cached token index $t$ so no static query-absorbed matrix exists.

Splitting keys and queries into orthogonal content and rotary subspaces $k_t = (W_{UK} c_t) \oplus (R_t k_t^{\mathrm{pe}})$, $q_s = q_s^{\mathrm{nope}} \oplus (R_s q_s^{\mathrm{pe}})$ decouples the two actions (`decoupled_mla_rope_exact_factorization`),

$$\langle q_s, k_t \rangle = \langle W_{UK}^\top q_s^{\mathrm{nope}}, c_t \rangle + \langle R_s q_s^{\mathrm{pe}}, R_t k_t^{\mathrm{pe}} \rangle,$$

eliminating phase-absorption leakage identically across all positions $(s, t)$ and all anisotropic $W_{UK}$, while linearity of $R_t$ preserves zero-overhead key-bias splitting $R_t(W_k h + b_k) = R_t(W_k h) + R_t b_k$ (`linear_rope_kbias_exact_split`).

## 2. Projective Online-Softmax Rescaling Drift, Phase Amplification, and Monoid Invariance

Representing an attention tile by its positive denominator $Z_k = \sum_{i \in T_k} w_i > 0$ and value-weighted numerator $N_k = \sum_{i \in T_k} w_i v_i$ places the tile output $O_k = N_k / Z_k$ in projective space $\mathbb{P}(\mathbb{Q}_{>0} \times \mathbb{Q}^d)$. Under an inter-tile log-max frame shift $\alpha = p / q \in \mathbb{Q}_{>0}$, rescaling numerator and denominator jointly preserves the exact global reduction (`online_softmax_tile_gauge_invariance`, `online_softmax_joint_rescale_invariance`: $(\alpha N_1 + \alpha N_2) / (\alpha Z_1 + \alpha Z_2) = (N_1 + N_2) / (Z_1 + Z_2) = O_{\mathrm{full}}$), whereas omitting $\alpha$ on an unaligned accumulator produces the exact algebraic drift (`online_softmax_asymmetric_drift_identity`, `online_softmax_asymmetric_drift_nonzero`):

$$\frac{N_1 + \alpha N_2}{Z_1 + \alpha Z_2} - \frac{N_1 + N_2}{Z_1 + Z_2} = \frac{(1 - \alpha)(N_1 Z_2 - N_2 Z_1)}{(Z_1 + \alpha Z_2)(Z_1 + Z_2)}.$$

This drift is nonzero whenever $\alpha \neq 1$ and the two tile means $N_1 / Z_1 \neq N_2 / Z_2$ differ (`-31/112` on the canonical two-tile witness $Z_1 = 5, N_1 = 2; Z_2 = 11, N_2 = 23; \alpha = 1/2$ where $O_{\mathrm{full}} = 25/16$ shifts to $9/7$, `online_softmax_canonical_witness_minus_31_112_and_D_175_64`). Moreover, whenever $0 < \alpha < 1$, shrinking the denominator from $Z_1 + Z_2$ to $Z_1 + \alpha Z_2$ inflates tile $1$'s attention mass by $\frac{Z_1 + Z_2}{Z_1 + \alpha Z_2} > 1$ (`online_softmax_phase_amplification_denominator_shrink`: ratio $32/21 > 1$), amplifying signed phase perturbations on tile $1$, whereas the exact backward softmax Jacobian $dS_i = p_i(dP_i - D)$ with $D = \langle dO, O \rangle$ (`175/64` at $dO = 7/4$) conserves $\sum_{i=1}^n dS_i = 0$ across arbitrary sequence length $n$ (`online_softmax_arbitrary_len_grad_zero_sum`). Once tiles are mapped into a common projective chart, tile merging is strictly commutative, associative, and invariant across arbitrary split-K reduction trees (`online_softmax_monoid_comm`, `online_softmax_monoid_assoc`, `online_softmax_four_tile_tree_invariance`, `master_braided_mla_rope_flash_theorem`).

## 3. Recursive Mechanism Analysis: Why Naive Composition Interferes

1. **Surface failure:** Inserting RoPE after latent key decompression obstructs query-side cache absorption (`32/25` commutator norm squared), and split-K online softmax under mismatched block rescaling drifts (`-31/112`) while magnifying signed phase errors (`32/21`).
2. **Operator mismatch:** Query absorption requires associativity $(q^\top R_s^\top)(R_t W_{UK} c) = (q^\top R_s^\top R_t W_{UK}) c$ with a key-position-independent operator on $q$, while online softmax merges ratios $N_k / Z_k$ computed in distinct local log-max frames $m_k$.
3. **Underlying geometry:** In $\mathbb{Q}[i]$, every $2 \times 2$ real operator splits into a complex-linear conformal term $\gamma z$ and a conjugate-linear anisotropic shear $\delta \bar{z}$; unit-circle rotation $u \in S^1$ commutes exclusively with $\gamma z$ and rotates $\delta \bar{z}$ by $u^2$, yielding $\|[u, L]\|_F^2 = 8 (\operatorname{Im} u)^2 |\delta|^2$. Meanwhile, $(Z_k, N_k)$ are homogeneous coordinates on a projective ray $(Z_k : N_k)$, where componentwise addition $(Z_1 + Z_2 : N_1 + N_2)$ is well-defined on rays only after fixing a common affine gauge section.
4. **Hidden assumption and structural cure:** Naive fusion treats rotary phases as scalar-commuting multipliers and treats $(Z_k, N_k)$ as Euclidean vectors rather than chart-dependent projective representatives. Orthogonalizing content compression from rotary phase (`Decoupled-RoPE`) and enforcing homogeneous chart transitions $(\alpha_k Z_k, \alpha_k N_k)$ restores both static latent absorption and associative monoid reduction.

## 4. Explicit Falsifiers

- **Falsifier 1 (RoPE-MLA commutativity):** Any nontrivial rational rotary block $R(t) \in SO(2, \mathbb{Q})$ ($t \neq 0$) and non-conformal $2 \times 2$ matrix $W$ ($(a - d)^2 + (b + c)^2 > 0$) satisfying $[R(t), W] = 0$.
- **Falsifier 2 (Asymmetric tile rescaling):** Any two tiles with $Z_1, Z_2 > 0$, unequal tile means $N_1 Z_2 \neq N_2 Z_1$, and positive scale $\alpha \neq 1$ for which $(N_1 + \alpha N_2) / (Z_1 + \alpha Z_2) = (N_1 + N_2) / (Z_1 + Z_2)$.
- **Falsifier 3 (Decoupled monoid invariance):** Any token pair $(s, t)$ or multi-tile partition tree where Decoupled-RoPE + Homogeneous Projective Online-Softmax differs from full unpartitioned attention, or where $\sum_i dS_i \neq 0$.

## 5. Reproduction

```bash
cd studies/braided-mla-rope-flash-lean
chmod +x reproduce.sh
./reproduce.sh
```
