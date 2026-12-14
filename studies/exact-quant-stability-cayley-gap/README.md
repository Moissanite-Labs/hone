# What happens between two quantisation levels?

The same two rounding errors enter several rows of a weight-tied update.
The centre and all four corners are stable. Even **5,376 grid evaluations
per block** miss a region where the iterates can grow without bound. In the three-state block it takes 22 box visits to exhibit one such
point. The extra state feeds back into the instability.

Hone's [quantisation and contraction check](../../docs/PREREGISTRATION.md)
asks when reusing a small set of weights in SRAM can defeat residual halting.
These are constructed blocks for that question. They describe frozen
weight errors, with exact state arithmetic. A trained checkpoint, per-step
activation rounding and the full spherical projection would each need
their own check.

## Reproduce

From this directory on Linux with Python 3.10+ and GCC with ASan and UBSan,
run the following. The study needs no Python packages or accelerators.

```sh
./check.sh
python3 -I -B gap.py
```

[The runner](check.sh) repeats the tests in isolated Python, with optimisation,
and with warnings as errors. Each mode compiles [the C11 screen](screen.c)
at `-O3` and under both sanitisers. [The comparison](test_screen.py)
checks the complete output of both builds against independently computed
rational values for 91 subdivision trees and 1,604 Krawczyk steps, including
singular inputs and inconclusive boxes.

To inspect a search and two Krawczyk images, build the screen in a temporary directory.

```sh
work=$(mktemp -d)
cc -O3 -std=c11 -Wall -Wextra -Werror screen.c -o "$work/screen"
printf '%s\n' 'B 3 -49 33 0 18' 'K 293 4 1600 -240' 'K 384 4 1600 -256' | "$work/screen"
rm "$work/screen"
rmdir "$work"
```

* `B n a b tweak depth` selects a pencil from the table below with integer
  shifts up to 80 in magnitude, a change of at most 8192 units in $Uk$ and
  depth 0 through 32. Each line gives the decision, midpoint in units of
  $1/U$, then the box maximum and midpoint score in units of $1/(4032U^2)$.
  A witness ends the search. A stable verdict requires a complete cover.
  If the budget runs out without either, the result is `unresolved`.
* `K m r g h` uses units of $1/768$ for midpoint, positive radius, gain and
  bias, each at most 4096 in magnitude. It returns the two rational image
  endpoints in the same units and a strict inclusion bit, or `singular`.
  The last two requests above isolate the middle branch and encounter a fold.

The timed C runs visit 8,174,417 nodes across 300,000 searches and compute
8,000,000 scalar images. On one i9-11900H core with GCC 16.2, three local
runs gave 148–157 million visits/s and 198–202 million images/s. Timing
includes process launch and a checksum, omits trace formatting and varies
with the host. These rates apply to the specialised integer kernels.
The general rational proofs run separately.

## Three misses in a continuous box

Let $U=2^{21}$, $\Delta=1/2$, $(x,y)\in[-1/4,1/4]^2$,
$u=x-a/512$ and $v=y-b/512$. The two-state matrix and its determinant are

$$
A_2=\begin{pmatrix}u&k+v\\v-k&-u\end{pmatrix},
\qquad d=k^2-u^2-v^2.
$$

For three states, copy the old first coordinate into the third and add
one eighth of the old third coordinate to the second update. For four,
shift the third into the fourth and feed back one quarter of the old
fourth instead. Thus the characteristic polynomials are $z^2+d$,
$z^3+dz-(k+v)/8$ and $z^4+dz^2-(k+v)/4$.

| States | $(a,b)$ | $Uk$ | Interior $(512x,512y)$ | Jury score minus one | Visits |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | $(41,-57)$ | 2097153 | $(41,-57)$ | $4194305/4398046511104$ | 21 |
| 3 | $(-49,33)$ | 2080704 | $(-49,41)$ | $32321/68719476736$ | 22 |
| 4 | $(65,-33)$ | 1835009 | $(65,31)$ | $4194305/4398046511104$ | 22 |

The positive excess certifies $\rho>1$. [The tests](test_schur.py)
also check a negative leading Schur–Cohn minor at each witness. At the
centre all entries are exactly representable in binary32, and all three
matrices are non-normal. We test their exact values, the corners and every
Cartesian grid with coordinates $-1/4+i/(2(N-1))$ for $0\le i<N$ and
$N=16,32,64$. All pass. **Subtract four from each $Uk$** and the entire
closed box passes with $\rho<1-2^{-24}$.

[The linear proof](LINEAR.md) derives the scores, the margin and the
resulting bounded-input bounded-output guarantee. The same proof explains
why a fixed realisation matters. In the stable two-state control, alternating
two permitted realisations makes the two-step map expand.

## Losing an attractor as precision falls

[The nonlinear verifier](nonlinear.py) uses independent `Fraction` intervals.
The state consists of a rational gate and a leaky memory coordinate,

$$
x'=F(x)=h+\frac{gx}{1+x^2},\qquad y'=x/4+\ell y.
$$

Take $\ell=1/2$ unless specified. With $b$ fractional bits, follow the
adverse endpoint of a zero-centred auxiliary rounding error of radius
$e_b=2^{-b-1}$. Coarsening admits that endpoint. Other errors in the same
box can produce different behaviour.

| Parameter path | Finer | Threshold | Coarser |
| --- | --- | --- | --- |
| $g=25/12,\ h=-1/4-e_b$ | $b=3$, two attractors and a saddle | $e=1/12$, fold at $h=-1/3$ | $b=2$, one attractor |
| $g=-15/16-e_b,\ h=0$ | $b=4$, global contraction $31/32$ | $b=3$, flip at $g=-1$ | $b=2$, saddle and attracting two-cycle |

For a residual $R$, midpoint $m$ and $Y=R'(m)^{-1}$, the
[Krawczyk operator](https://na.math.kit.edu/alefeld/download/2009_Verified_Numerical_Computation_for_Nonlinear_Equations.pdf)
encloses the image of $s\mapsto s-YR(s)$ in
$m-YR(m)+(I-YR'(X))(X-m)$. Strict inclusion gives a self-map and
a contraction in the sup norm weighted by the box radii. The checker
rejects overlapping root enclosures and declines to classify a multiplier
interval touching the unit circle. The two multipliers at a fixed point
are $F'(x)$ and $\ell$. Changing $\ell$ to $3/2$ at $g=2,h=x=0$ gives
a repeller.

**Fold.** Clear the positive denominator to obtain
$R=(1+x^2)(x-h)-gx$. At $g=25/12$ the graph $h=H(x)=x-gx/(1+x^2)$ has
derivative $(x^2-1/4)(x^2+13/3)/(1+x^2)^2$. Its three monotone pieces
exhaust the real roots. The two outer branches attract since
$-25/96\le F'(x)<1$ there. The middle branch has $F'(x)>1$.
Continuation from opposite sides therefore loses the followed attractor
at opposite folds. At $(x,h)=(1/2,-1/3)$ the fixed residual is singular.
The augmented equations $(R,R_x)=0$ have determinant $55/12$ there,
and $-55/12$ at $(-1/2,1/3)$. [The tests](test_nonlinear.py) certify both inclusions.

**Flip.** The fixed equation stays regular at $(x,g)=(0,-1)$. It is the
return equation $F(F(x))-x=0$ that loses its simple root. Augmenting $R$
by $(1+x^2)^2+g(1-x^2)$ isolates the $-1$ multiplier with determinant 2.
The multiplier crosses with slope one and $F(x)=-x+x^3-x^5/(1+x^2)$
at threshold. For $g<-1$, $x^2=-1-g$ gives a genuine pair of phases.
At $g=-17/16$ the verifier isolates $x=\pm1/4$, $y=-x/6$ with return
multipliers $225/289$ and $1/4$.

## The registers can agree and still oscillate

Apply the same update to eight registers, then lazily mix each channel
over the coupled binary product in [the gap proof](GAP.md). Its
unnormalised gap is 16 and degree is 14. The lazy operator scales every
pairwise difference by $1-16/28=3/7$ and fixes the common state.

[The coupled check](test_coupling.py) bounds the sup norm of $(3/7)A$
below one on all three boxes. For the nonlinear fold the corresponding
disagreement factor is at most $(3/7)(25/12)=25/28$. Either single
spectral endpoint gives only a gap of 12, too weak to certify this step.
Yet registers started together at a linear blowup witness retain the
unstable mode, and the synchronised nonlinear two-cycle survives exactly.
A small disagreement residual alone cannot tell Hone that refinement
has settled.
