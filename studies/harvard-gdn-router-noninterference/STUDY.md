# What survives a visual write?

A recurrent state can retain every protected coordinate while the next router replaces all eight selected experts. The distinction matters because a proof about what a key can write says very little about what a subsequent computation can read.

The public prior art is [blearyhope/Qwen4-35B-A3B-Genjutsu](https://huggingface.co/blearyhope/Qwen4-35B-A3B-Genjutsu/tree/6957cf57545243879d0c042a10315e7259ff9394) (Apache-2.0). The motivating image measurements put 66.3–70.7% of spectral energy at periods below four pixels, with boundary peaks at [0,0] and [13,13] on a 14 × 14 grid. The reported effective rank of the 196 merged tokens was 166.1–169.2. These are contextual measurements from a separate analysis. This study uses synthetic inputs throughout and makes no inference about the actual keys, states or routing decisions of the cited system.

## When does a sequence of projections erase a state?

For a row of the gated delta recurrence, write

$$
S_t = S_{t-1} D_t + \beta_t(v_t-S_{t-1}k_t)k_t^\top .
$$

Take $D_t=I$ and $\beta_t=1/(k_t^\top k_t)$. The homogeneous right factor $I-P_k$ is an orthogonal projection with $P_k=kk^\top/(k^\top k)$. A Householder reflection would have a factor of two and would preserve norm.

Consider the row $(0,1)$ and keys $(1,0),(1,1)$. Their determinant is one. The first projection leaves the row alone and the second leaves $(-1/2,1/2)$, with squared norm $1/2$. Linear independence therefore fails as a one-pass criterion. Effective rank before a key map into 128 dimensions gives even less information about this product.

An orthonormal basis does suffice. The update with key $e_i$ writes $v_i$ in column $i$ and leaves the earlier columns fixed. Taking every value zero proves annihilation of the homogeneous product on the basis, hence on the whole space. Any further right factors preserve zero. To obtain a particular final state $T$, take $v_t=T k_t$ throughout, including any additional steps. Each step then acts on $S-T$ by the homogeneous factor. Arbitrary subsequent values can change the target.

The exact replay cycles through 128 axes for 196 steps, scaling keys by 1, 2 and 3 in turn. It tracks every diagonal entry of the residual operator and checks an affine write to the negative of the initial row. Both squared errors are zero. Stopping one step before a full sweep leaves an untouched column.

## Two separate obligations

### L1a · Harvard-GDN

Let $P^2=P=P^\top$, $Pk_t=0$ and $D_tP=P$. Then $k_t^\top P=(Pk_t)^\top=0$. Right multiplication by $P$ gives $S_tP=S_{t-1}P$, so $S_tP=S_0P$ for every prefix. There is no restriction on stream length, values or gain. A scalar decay must equal one on a nonzero protected space. Separate decay on the complementary block is admissible.

For a concrete split take $P=\tfrac12\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ and row $(c+m,c-m)$. Its projection is $(c,c)$. The key $(1,-1)$ with value $2M$ and gain $1/2$ replaces $m$ by $M$. A router reading $(c,m)$ can now choose its second expert with arbitrarily large lead $M-c$ although the protected state has not moved. Only the score lead is unbounded. The number of replacements is at most $k$.

### L2a · Bound every tainted contribution to the logits

Let $A$ be the clean set of $k$ winners, separated from all outsiders by $\Delta>0$. If each logit moves by at most $r$, every winner still leads every outsider by at least $\Delta-2r$. Thus $2r<\Delta$ preserves the set, including when scores tie within it. At equality, scores $(0,2r)$ can become $(r,r)$ and a lower-index tie rule changes the winner.

Keep the control and data origins separate through the readout. In the example the untrusted scalar $m$ enters only through

$$
x(m)=\frac{(2m,1-m^2)}{1+m^2},\qquad
u_{j+1}=\tfrac12(Bu_j+x),\qquad
B=\tfrac14\begin{pmatrix}3&1\\1&3\end{pmatrix},\quad u_0=0.
$$

The Cayley image has unit norm. The Birkhoff matrix is a convex combination of the identity and swap. The two poles of $B/2$ are $1/2$ and $1/4$, both inside the unit circle by the scalar Schur–Cohn test. Each update preserves the unit infinity ball. Read $s=\gamma (u_2)_1$ with $0\le\gamma\le1$. For fixed control, gate rows with data coefficient of magnitude at most one give $r\le2$ between any two such reads. More generally the product of the data row norm, gain and clean-to-perturbed displacement must fit the strict margin budget. A derivative bound alone needs an input radius.

Each of 64 tasks cyclically places eight rows scoring $c-s$, eight scoring $s$ and 240 scoring $-c$. The starting index is $8t$ modulo 256. The clean control cycles through 6, 7 and 8. The data cycles through $-1,0,1$ in blocks of three. The unguarded read is $11m/16$, matching the guarded read at both endpoints. Each perturbed task writes $M=1024+t$. For the first task the unguarded scores of the two competing groups become $-698$ and $704$.

| Quantity | Exact result |
| --- | ---: |
| Maximum control drift | 0 |
| Replaced slots with L1a alone | 512 / 512 |
| Replaced slots with L1a and L2a | 0 / 512 |
| Minimum guarded clean gap | 37/8 |
| Maximum measured logit displacement | 7064435/9435176 |
| Clean exact-set accuracy loss | 0 / 64 |
| Maximum clean logit error relative to baseline infinity norm | 1/96 |

Both clean metrics must stay within 2%. This is a routing task with a prescribed target set. Expert outputs, routing weights within the set and downstream task quality remain unconstrained. Any untracked path to a gate would require its own bound.

For the rounding control put $b=2^{54}$. Scores $(b,b+3)$ move to $(b+1,b+2)$. The exact gap falls from three to one and the winner stays at index one. Binary64 spacing is four here. Nearest-even rounding changes the second pair to a tie at $b$ and selects index zero. The only floating-point operations in the replay are in this negative control.

### L1b · Spectral witnesses

A 2 × 2 mean preserves constants and sends the checkerboard $(1,-1;-1,1)$ to zero. For a period-three stripe $(2,-1,-1)$, circular adjacent averages have one quarter of the original energy. An entire short-period band does not vanish.

For the PC-WSC witness solve $(H+aI)y=Hx$ in an eigenbasis with $a>0$. Each component has multiplier $\lambda/(\lambda+a)$ for $\lambda=\sigma_i^2$. If $q\lambda\le a$ the multiplier is at most $1/(q+1)$. If $qa\le\lambda$ the loss is at most that much. With $a=100$ and eigenvalues 1 and 10000 the gains are $1/101$ and $100/101$. Interpreting a weak direction as off-manifold requires calibration. Neither filter establishes a router margin.

## L4 · Which output carries the information?

On finite alphabets, positive mutual information entails two supported inputs with different conditional output rows. Otherwise every conditional row equals the marginal and every likelihood ratio on support is one. A differing cell supplies a binary readout whose probability depends on the input. This proves the existence of a sensitive readout. An implementation can return a semantic bit verbatim and hold a separate control bit constant, without any schema.

For a uniform binary source write $p_j,q_j$ for conditional counts with common mass $M$. A binary decision on a subset $A$ has error $D$ and satisfies

$$
1-2D=\frac{\sum_{j\in A}(q_j-p_j)}{M}
\le \frac{\sum_j\max(q_j-p_j,0)}{M}
=\operatorname{TV}(p/M,q/M).
$$

Consequently any decision required to recover this bit better than chance must depend on it. The bound applies to the specified decision. For a binary erasure channel with rows $(3,0,1)$ and $(0,3,1)$ the erasure flag is independent of the input and a received bit reveals it exactly. Thus $I=3H(X)/4\le3/4$ bit with equality for the uniform prior. The exact likelihood product is $2^{8I}=64$. Enumerating all eight binary decisions gives minimum error $1/8$ and variation $3/4$, attaining $1-2D=C$ for this channel. This identity is specific to erasure.

A capability check can preserve the semantic output while mapping both untrusted requests to denial and passing trusted requests through. Its untrusted action variation is zero. This relies on the integrity of the provenance bit. Discretisation alone allows any distinguishable valid symbol to condition an action.

## Reproduction and scope

Run `./check.sh` with Python 3.10 or later, a C11 compiler with signed 128-bit integers and sanitizers, and Lean 4.36.0. The script compares three interpreter modes and both independent C builds byte for byte with `certificate.json`. The integer input stream contains fixture parameters and case fields in the order declared by `Case`. It carries no verdicts. Each of 12 small positive controls has eight single-fault variants covering a short sweep, key leakage, decay, margin equality, a bypass, swapped eigenvalues, a corrupted checkerboard and a false capacity. All 96 must fail for their assigned reason. Timing counts individual strict winner–outsider margin tests on mixed passing and failing pairs.

The arrays `sweep`, `filters` and `channel` record the two squared errors, the box mean and stripe energy ratio followed by the two gains, and the information, minimum error, variation and untrusted action spread respectively. The four `binary64` indices give exact clean and moved winners followed by their rounded counterparts.

Lean checks row identities with explicit scalar laws, the finite sweep, prefix invariance, pairwise separation after a common integer scaling and shift, filter identities, finite readout bounds and the erasure likelihood product. The entropy argument above uses the binary entropy maximum. The executable replays check concrete matrices, rounding behaviour and the synthetic benchmark separately. Each declared theorem has its own axiom report and the compiled library undergoes fresh kernel replay.
