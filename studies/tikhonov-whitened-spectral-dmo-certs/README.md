# Tikhonov-Whitened Spectral Bounds and Finite-Mixture Depth Decomposition Certificates

Calibrating a quantised layer strictly against an empirical activation covariance $H \succeq 0$ can drive calibration MSE $\operatorname{tr}(\Delta H \Delta^\top)$ to zero while leaving out-of-distribution amplification along $\ker(H)$ completely unbounded. In weight-tied or looped architectures, a closely related blind spot shows up twice: first across passes when a single loop's Hessian $H^{(1)}$ hides curvature living in $H^{(2)}$, and second in the depth-marginalisation objective itself, where minimising expected per-depth cross-entropy penalises genuine multi-depth specialisation by a strictly positive KL divergence $\mathrm{KL}(\pi \| r) > 0$.

This study packages exact, machine-checked certificates for both operators and their coupling across four independent verification layers: a standalone Pure-`Init` Lean 4.36.0 proof module (`143/143` exported theorems with literally `[]` axioms, checked by `leanchecker --fresh`), an exact rational Python verifier (`int` and `fractions.Fraction`, zero floats, zero bare `assert`s, three isolated `-I` modes), a strict ISO C11 verifier and benchmark kernel (`-O3` and ASan/UBSan, byte-identical JSON certificate output), and a 68-mutant runtime kill suite.

## Prior Art and Scope

The two underlying frameworks are prior art, not claimed as new algorithms here:

- **Distributionally Robust Quantisation (DRQ)**, `arXiv:2610.11226`, which regularises calibration covariance via Tikhonov mixing $C = (1-\beta)H + \beta I$ to guard against distributional shift.
- **Depth-Marginalised Objective (DMO)**, `arXiv:2612.14712`, which replaces expected per-depth cross-entropy with the log-mixture objective and identifies the Jensen gap $L_{\mathrm{Exp\text{-}CE}} - L_{\mathrm{DMO}} = \mathrm{KL}(\pi \| r) \ge 0$.

What this directory contributes is a self-contained formal and computational verification suite pinning down the exact Löwner inequalities, an explicit large-spectrum obstruction separating two candidate spectral caps, exact multi-pass covariance dominance and minimax uniqueness, and a constructive rational/polynomial proof of the weighted DMO Jensen gap (with exact equality-iff-constant-likelihood) that avoids logarithms and floating-point arithmetic altogether.

All numerical witnesses in `certificate.json` and the C11 benchmark are synthetic rational and fixed-dimension constructions. Nothing here trains a neural network, loads model weights, or makes an empirical perplexity claim.

## Mathematical Summary

### 1. Tikhonov-Whitened Spectral Bounds and the Large-Spectrum Obstruction

For a symmetric positive-semidefinite Hessian $H \succeq 0$ with $H \preceq \lambda_{\max}(H) I$, regularisation weight $\beta \in (0, 1]$, and $C = (1-\beta)H + \beta I$:

- **Löwner envelope**: $\beta I \preceq C \preceq ((1-\beta)\lambda_{\max}(H) + \beta) I \preceq (\lambda_{\max}(H) + \beta) I$, strictly positive-definite on every non-zero direction.
- **Whitened Rayleigh bound**: Writing $M_- = C^{-1/2}\Delta^\top\Delta C^{-1/2}$, every test direction $v$ obeys
  $$\|\Delta v\|_2^2 \le \lambda_{\max}(M_-)\, v^\top C v \le \lambda_{\max}(M_-)\bigl((1-\beta)\lambda_{\max}(H) + \beta\bigr)\|v\|_2^2,$$
  tightening on $\ker(H)$ to $\|\Delta v\|_2^2 \le \beta \lambda_{\max}(M_-)\|v\|_2^2$, together with the inverse spectral envelope $\lambda_{\max}(M_-) \le (1/\beta)\|\Delta\|_2^2$.
- **Exact rank-1 OOD witness**: On $H = \operatorname{diag}(h, 0)$ and $\Delta = \begin{pmatrix} 0 & \gamma \\ 0 & 0 \end{pmatrix}$, pure calibration error vanishes ($\operatorname{tr}(\Delta H \Delta^\top) = 0$) while $\|\Delta e_2\|_2^2 = \gamma^2$ can exceed any bound $B$. Adding $\beta > 0$ fixes $\operatorname{tr}(\Delta C \Delta^\top) = \beta \gamma^2$ exactly, capping OOD error unconditionally via
  $$\|\Delta v\|_2^2 \le \frac{1}{\beta}\,\lambda_{\max}\!\left(C^{1/2}\Delta^\top\Delta C^{1/2}\right)\|v\|_2^2 \le \frac{1}{\beta}\operatorname{tr}(\Delta C \Delta^\top)\|v\|_2^2.$$
- **Why $(1/\beta)\lambda_{\max}(M_-)$ does not bound $\|\Delta\|_2^2$ unconditionally**: Because $C$ scales up along large eigenvectors of $H$, dividing by $C$ in $M_- = C^{-1/2}\Delta^\top\Delta C^{-1/2}$ shrinks the whitened eigenvalue whenever $\lambda_{\max}(H) > 1/\beta$. On $H = \operatorname{diag}(100, 0)$, $\beta = 1/2$, $\Delta = \operatorname{diag}(10, 0)$, we get $c_{11} = 101/2$, $\lambda_{\max}(M_-) = 200/101$, and $(1/\beta)\lambda_{\max}(M_-) = 400/101 < 100 = \|\Delta\|_2^2$, whereas the sharp Rayleigh product $c_{11}\lambda_{\max}(M_-) = 100$ and the calibration-weighted form $(1/\beta)\lambda_{\max}(M_+) = 10100 \ge 100$ both hold. Both the positive bounds and this explicit counterexample are proved in Lean and verified in Python and C11.

### 2. Joint Dual-Loop and $D$-Pass Covariance Dominance

When a weight-tied layer runs across two passes seeing distinct Hessians $H^{(1)}, H^{(2)} \succeq 0$, the joint covariance $H^{\mathrm{joint}} = \frac{1}{2}(H^{(1)} + H^{(2)}) + a I$ satisfies $2 H^{\mathrm{joint}} = (H^{(1)} + a I) + (H^{(2)} + a I) \succeq H^{(k)} + a I$ for both $k \in \{1, 2\}$ (factor-2 domination).

- **Exact minimax uniqueness**: Across convex combinations $\theta H^{(1)} + (1-\theta)H^{(2)}$ with $\theta \in (0, 1)$, the worst-case single-pass inverse weight $\max(1/\theta, 1/(1-\theta))$ is uniquely minimised at $\theta = 1/2$ with value $2$.
- **Orthogonal-subspace counterexamples**: For $H^{(1)} = \operatorname{diag}(h_1, 0)$ and $H^{(2)} = \operatorname{diag}(0, h_2)$, calibrating only on $H^{(1)}$ gives zero pass-1 loss while incurring pass-2 error $h_2 \gamma^2$; even after adding isotropic damping $a I$ to pass 1, choosing $h_2 = K a + 1$ forces pass-2 error above $K$ times the regularised pass-1 loss for arbitrarily large $K$, whereas $2 H^{\mathrm{joint}}$ dominates both passes unconditionally.
- **General $D$-pass form**: For positive pass weights $w_1, \dots, w_D$, the weighted sum dominates $w_k q_k$ for every pass $k$, and uniform weighting $w_k = 1/D$ is minimax optimal across arbitrary positive-semidefinite pass curvature vectors.

### 3. Finite-Mixture Depth Decomposition (Exact Rational DMO Jensen Gap)

For positive integer weights $w_1, \dots, w_D$ with $W = \sum_{d=1}^D w_d$, prior weights $\pi_d = w_d / W$, positive per-depth likelihoods $p_d > 0$, mixture likelihood $P_{\mathrm{mix}} = S / W$ (where $S = \sum_d w_d p_d$), and posterior responsibilities $r_d = w_d p_d / S$:

- **Exact rational and cross-ratio identities**: $\sum_d r_d = 1$, $\pi_d / r_d = P_{\mathrm{mix}} / p_d$, $(r_i / \pi_i)/(r_j / \pi_j) = p_i / p_j$ for all pairs $(i, j)$, and the exponentiated KL product reduces without logarithms to
  $$K_W = \prod_{d=1}^D \left(\frac{\pi_d}{r_d}\right)^{w_d} = \frac{S^W}{W^W \prod_{d=1}^D p_d^{w_d}} = \exp\!\bigl(W\,\mathrm{KL}(\pi \| r)\bigr).$$
- **Universal constructive AM–GM and equality criterion**: From a constructive integer Bernoulli step identity proved with zero axioms in Lean, $W^W \prod_d p_d^{w_d} \le S^W$ holds for every list of positive weights and likelihoods, with equality if and only if $p_1 = \dots = p_D$. Any non-constant depth likelihood profile forces strict inequality $K_W > 1$ (equivalently $\mathrm{KL}(\pi \| r) > 0$).
- **Sharp collapse and unbounded specialisation witnesses**: For two equal-weight depths, $(p_1 + p_2)^2 = 4 p_1 p_2 + (p_1 - p_2)^2$; on $(p_1, p_2) = (9/10, 1/10)$, this yields $K_2 = 25/9 > 1$. More generally, for any $R \in \mathbb{N}$, taking $M = 4R + 1$ gives $R \cdot 2^2 M < (M + 1)^2$, so expected cross-entropy can penalise sharp depth specialisation by an arbitrarily large factor.
- **Coupled certificate (`coupled_tikhonov_dmo_certificate`)**: Joins the Tikhonov Löwner bound, whitened Rayleigh bound, multi-pass weighted dominance, and strict DMO specialisation gap in a single zero-axiom theorem.

## Verification Results

All numbers below come directly from `./check.sh` on Lean `v4.36.0`, Python 3, and GCC ISO C11:

| Layer | What is verified | Measured result |
| --- | --- | --- |
| Lean 4 (`lean/TikhonovDmoCert.lean`) | Pure-`Init`, `-DwarningAsError=true`, `VerifyAxioms.lean`, `leanchecker --fresh` | `143/143` exported theorems with literally `[]` axioms, `0` warnings, `leanchecker --fresh` exit `0` |
| Python (`python/verify_tikhonov_dmo.py`) | `56` exact rational Sylvester-minor, identity, and witness checks across `-I -B`, `-I -O -B`, `-I -B -W error` | Byte-identical to `certificate.json` in all 3 modes |
| C11 (`src/tikhonov_dmo_cert.c`) | `-std=c11 -Wall -Wextra -Werror -pedantic` under `-O3` and `-O1 -fsanitize=address,undefined` | Byte-identical to `certificate.json`; identical `bench_sink=2087463.108399` |
| C11 `--bench` (`-O3`, 8×8 Cholesky + power iteration) | Whitened Rayleigh certs (`res=7.25e-12`, `cholesky_ok=1`), dual-loop balancer (`cholesky_ok=1`), DMO evaluator | `193.9k` Rayleigh certs/s, `2.00M` dual-loop balances/s, `18.57M` DMO evals/s |
| Mutation gate (`python/mutate_tikhonov_dmo.py`) | `28` Python source + `20` C11 compiling source + `20` adversarial JSON input overrides | `68/68` runtime kills (`0` survived, `0` compile-error false kills) |

Selected exact values recorded in `certificate.json`:

- $C = \frac{1}{2}H + \frac{1}{2}I$ leading integer-scaled Sylvester minors: `[5, 19, 109, 501]`; $\mu C - \Delta^\top\Delta$ ($\mu = 20$): `[48, 1743, 90553, 3716869]`.
- Large-spectrum witness ($\lambda_{\max}(H)=100, \beta=1/2, \|\Delta\|_2^2=100$): $\lambda_{\max}(M_-) = 200/101$, $(1/\beta)\lambda_{\max}(M_-) = 400/101 < 100$, while $c_{11}\lambda_{\max}(M_-) = 100$ and $(1/\beta)\lambda_{\max}(M_+) = 10100$.
- Dual-loop orthogonal witness ($h_1=3, h_2=7, \gamma=5, a=1$): Loop-1 loss `0`, Loop-2 loss `175`, $2 H^{\mathrm{joint}}$ loss `225`; regularised witness ($K=1000$): Loop-1 regularised loss `1`, Loop-2 loss `1001`, $2 H^{\mathrm{joint}}$ loss `1003`.
- DMO exact rational factors $K_W$: uniform 2-depth `1`, sharp 2-depth `(9/10, 1/10)` `25/9`, weighted 3-depth `w=(1,2,3), p=(1/2,1/3,1/6)` `15625/8748`, constant 4-depth `1`, and strictly increasing 4-depth sweep $M \in \{1, 2, 4, 8, 16\}$: `1, 625/512, 2401/1024, 14641/2048, 130321/4096`.

## File Layout

- `lean/TikhonovDmoCert.lean` — standalone Pure-`Init` Lean 4.36.0 proof module (`143` exported theorems, literally `[]` axioms).
- `lean/VerifyAxioms.lean` — `#print axioms` audit covering all `143` exported theorems.
- `lean/lakefile.toml`, `lean/lean-toolchain`, `lean/lake-manifest.json` — pinned `leanprover/lean4:v4.36.0` build manifest.
- `python/verify_tikhonov_dmo.py` — exact `int`/`Fraction` verifier emitting canonical `certificate.json`.
- `src/tikhonov_dmo_cert.c` — strict ISO C11 verifier (byte-identical JSON) and `--bench` numerical kernel.
- `python/mutate_tikhonov_dmo.py` — 68-mutant runtime kill harness.
- `certificate.json` — golden canonical certificate verified byte-for-byte by Python and C11.
- `check.sh` — single-command verification runner for all six gates.

## Reproducing Locally

```bash
bash studies/tikhonov-whitened-spectral-dmo-certs/check.sh
```

The script requires Lean `v4.36.0` (with `lake` and `leanchecker`), `python3`, `cc` (with AddressSanitizer/UBSan), and `flock`. Lean build steps are serialised via `${LEAN_BUILD_LOCK:-/tmp/lean_build.lock}`.
