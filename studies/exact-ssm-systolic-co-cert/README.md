# Can a quantised recurrence keep issuing the right state?

The two-state INT4 update passes 5,376 grid evaluations and the pipeline
issues on each of the first 4,096 ticks. At a rounding error inside the box
the leading eigenvalue is $1+2^{-33}$. On tick 4,096 the read stage runs
out of credits. Even after repairing both, the state $(1,8)$ in Q15 codes
settles at $(2,8)$ under either binary32 or bfloat16 fused arithmetic.

All three observations concern the same coefficients and state loop. This
is a constructed test of [Hone's refinement and quantisation assumptions](../../docs/PREREGISTRATION.md).
The continuous result covers frozen linear dynamics. The timing result
assumes preloaded FIFOs and fixed delays. The arithmetic results cover
finite tables. They establish neither trained-model accuracy nor live
silicon performance.

## Reproduce

From the repository root on Linux with Python 3.10+ and GCC with ASan and
UBSan, run

```sh
sh studies/exact-ssm-systolic-co-cert/check.sh
```

The three isolated Python runs (ordinary, optimised, warnings as errors)
must agree byte for byte on the inputs, answers and report. Both C11
builds must then match every answer and sustain 10 million joint checks
per second on one CPU thread. The rate depends on the host.

## A small box that defeats three grids

Use $d=2,3,4$ and $b=4,6,8$ (INT4, INT6 and INT8). The two independent coordinates
$x,y\in[-1,1]$ perturb one low-bit weight and a frozen Q15 clip
coefficient by $X=2^{-b}x$ and $Y=2^{-16}y$. These are closed half-step
intervals. The centre is $c=1/4$, or 8,192 in Q15. At weight scale
$2^{1-b}$, the offsets $\pm2^{b-3}$ from the asymmetric zero point
$z=2^{b-1}-1$ decode to $\pm c$. The same errors enter several rows,
including the diagonal. The clip coefficient here is a gain in a fixed
linear region. Saturating a computed state is a separate operation below.

Take the first $d$ entries of $w=(X,Y,X+Y,X-Y)$ and write
$w_* = w(h_d,0)$ with $(h_2,h_3,h_4)=(1/2,-5/8,3/8)$ in normalised
coordinates. Set $e_b=2^{-(31+b/2)}$. With uniform diagonal shrink $s$,

$$
\begin{aligned}
t_0 &= 1-dc^2-\|w_*\|^2+e_b-s, & t &= t_0+2w^\top w_*,\\
u &= w+c\mathbf 1, & v &= w-c\mathbf 1,\\
A &= tI-uv^\top. &&
\end{aligned}
$$

The maximum unsigned code $2^b-1$ decodes to $t_0$ at scale
$S=t_0/2^{b-1}$. Recalibration subtracts $s/2^{b-1}$ from the original
diagonal scale, holding the tied error sensitivities fixed. The scales
are exact rational metadata. Every entry of $uv^\top$ is nonzero, and
each added state contributes to the feedback sum.

The characteristic polynomial is $(r-t)^{d-1}(r-\lambda)$ since $A$
acts by $t$ on the kernel of $v^\top$ and by $\lambda$ on $u$, where

$$
\lambda=t-v^\top u=1+e_b-s-\|w-w_*\|^2.
$$

At $s=0$ the centre, four corners and all points on each endpoint-inclusive
$16^2,32^2,64^2$ grid pass the strict Schur recursion. The first squared
distance alone explains the miss. With $n=15,31,63$, the grid abscissa
$2i/n-1$ differs from $h_d$ by at least $1/(8n)$. The ratio of
this squared lower bound in physical units to $e_b$ is at least
$2^{31-3b/2}/504^2$, which exceeds one even at $b=8$. The centre also
misses every peak.

[stability.py](stability.py) checks the [Schur–Cohn form](https://doi.org/10.1017/S0013091500004806)
two ways. At grid points it clears denominators and repeatedly eliminates
the constant term, requiring $|a_d|<|a_0|$ before replacing descending
coefficients by $a_0 a_i-a_d a_{d-i}$ for $i<d$. At an escape it expands
the characteristic coefficients directly from dense principal minors.
For lower triangular Toeplitz matrices with first columns
$(a_0,\ldots,a_{d-1})$ and $(a_d,\ldots,a_1)$ the full minor factors as

$$
\det(UU^\top-VV^\top)
=(1-t^2)^{(d-1)^2}(1-t\lambda)^{2(d-1)}(1-\lambda^2).
$$

The box bounds verify $0<t<1$, $\lambda>0$ and $t\lambda<1$.
Subdivision bisects the wider physical error interval, enclosing each
linear residual at the corners before squaring it. It discards cells
with $\lambda\le1$ throughout and returns a strictly interior cell
with lower bound above one, checking the dense minor at its midpoint.
For INT4 and $d=2$ the cell is
$[1/2,8193/16384]\times[0,1/2]$. At the peak itself the growing
eigenvector is $u$. Iteration there is unbounded in exact linear arithmetic.

The exact minimum shrink is $s_b=e_b+2^{-24}$. The squared distance
is nonnegative and vanishes at $(h_d,0)$, so every smaller shrink violates
the requested radius there. The interval bounds also put the entire
repaired spectrum in $(0,1-2^{-24}]$. Equality at the peak is allowed.

**Switching changes the result.** At the repaired INT4 two-state peak let
an input bit select $A$ or $A^\top$ (swap the two factors). They are
non-normal with identical frozen spectra. The check finds
$\det(I-A^\top A)<0$, so alternating the gates has a two-step eigenvalue
above one. A spectral radius bound here gives no common norm guarantee.

## What the first 4,096 issues hide

The state FIFO holds 64 interleaved contexts. In the two-by-two array the
northwest PE projects $v^\top q$, the northeast and southwest PEs take
complementary rows of $tq-u(v^\top q)$, and the southeast PE joins them.
Each PE is fully pipelined, with a constructed latency of
$L=db/2$ ticks for $d$ coefficients at two bits per stage.

```text
                 NE
               /    \
read  --->  NW        SE  --->  recalibrate / clip  --->  write
               \    /                                      |
                 SW                                        |
  ^                                                        |
  +--------------------- 64 contexts ----------------------+
```

Every actor has a one-token, one-tick self-loop. An edge with $M$ initial
tokens and delay $D$ receives a token $D$ ticks after each source firing.
A FIFO of capacity $C$ adds a reverse edge with $C-M$ credits. All
forward channels start empty except the state return.

| Channel | Data delay | Capacity | Credit delay |
| --- | ---: | ---: | ---: |
| Read to NW, clip to write | 1 | 2 each | 1 |
| Four PE links and SE to clip | $L$ | $L+1$ each | 1 |
| Write to read, state | 1 | 64 | 1 |
| Read to write, context tag | 1 | $4096+\Delta C$ | 4096 |

The slow acknowledgement path accepts one credit per tick. The first
write occurs after $H=2+3L$ ticks, so the first tag credit returns at
$4096+H$. With 4,096 tag slots, reads 0 through 4,095 all issue, passing
100-, 1,000- and 4,096-tick traces. The first missed issue is tick 4,096
(counting from zero).

For a trial rate $p/q$, [elastic.py](elastic.py) applies
[Karp's minimum cycle mean algorithm](https://doi.org/10.1016/0012-365X%2878%2990011-0)
to weights $qM-pD$. A negative mean rules out that rate. The sum of
maximum outgoing delays bounds every simple circuit denominator by $B$.
Bisection to width below $1/B^2$ isolates the minimum ratio. The solver
requires zero mean at the reconstructed rational, then independently
enumerates every simple circuit.

Either PE branch followed by the tag-credit return limits the original
rate to $4096/(4096+H)$. Issue $k$ at $k+H\lfloor k/4096\rfloor$ and
shift the other firings by their path delays. This attains the bound.
Consecutive issues are at least a tick apart, each local credit returns
within its channel's capacity in ticks, and the same context is read
again at least 64 ticks later, after writeback at $H+1\le51$.
The tag credit for issue $k$ is available exactly at issue $k+4096$.

An added tag slot contributes one token to each limiting circuit.
**$\Delta C=H$** permits issue $k$ at tick $k$ forever. One fewer gives
$(4096+H-1)/(4096+H)$. Extra space on other FIFOs cannot add tokens
to this circuit with the same preload. As a control, preloading only $H$
states leaves the repaired rate at $H/(H+1)$. The synchronous simulator
checks every actor through two gaps and recovery, then repeats at peak.

## Least repairs at each width

For each fixed dimension, minimise width, shrink and total FIFO slots.
The table counts physical data slots including the tag and context FIFOs,
with reverse credits representing free slots in those same FIFOs.

| $d$ | Bits | Minimum shrink in units of $2^{-35}$ | Original $M/D$ | Add tag slots | Total slots at peak |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 4 | 2052 | 4096/4110 | 14 | 4203 |
| 2 | 6 | 2050 | 4096/4116 | 20 | 4219 |
| 2 | 8 | 2049 | 4096/4122 | 26 | 4235 |
| 3 | 4 | 2052 | 4096/4116 | 20 | 4219 |
| 3 | 6 | 2050 | 4096/4125 | 29 | 4243 |
| 3 | 8 | 2049 | 4096/4134 | 38 | 4267 |
| 4 | 4 | 2052 | 4096/4122 | 26 | 4235 |
| 4 | 6 | 2050 | 4096/4134 | 38 | 4267 |
| 4 | 8 | 2049 | 4096/4146 | 50 | 4299 |

These are the three nondominated designs per dimension within the stated
family. Increasing width reduces the constructed excess while increasing
latency. For example, with three states and at most $2050/2^{35}$ shrink,
six bits is the least feasible width and 4,243 slots suffice. The excess
law is a design choice, so this frontier cannot predict the effect of
changing a trained block's width.

## Which state comes back?

[oracle.py](oracle.py) evaluates dense rows in rational Q15 code units.
Round to nearest with ties to even, then saturate to $[-32768,32767]$.
The first pre-rounding accumulator $a$ also gives the recalibrated readout
$\operatorname{clip}_{[0,2^b-1]}(z+\operatorname{round}(a/(32768S)))$.
Only the Q15 vector feeds back. Tag order and return times are checked on
4,160 issues with and without the extra slots. The 64 distinct seeds give
identical state sequences in issue order despite the time gap.

At the repaired two-state INT4 peak, the first row applied to $(1,8)$
gives $3/2-2^{-24}$ codes. [precision.py](precision.py) rounds operands
and each ordered fused sum once at 24 or 8 significant bits, using
rational arithmetic for zero and normal values. Both formats reach
$3/2$ and round up. The one-code discrepancy persists for all 65 updates
of context zero. Separate cancellation and saturation controls expose a
lost positive residual and a wrong clip decision even when saturation
hides the error. Each format also misses 18 of 54 affine probes at and
immediately around the two half-step boundaries.

[replay.c](replay.c) computes the projection and rank-one update in
integers. For grid denominator $n\le63$, $N=2^{35}n^2<2^{47}$ clears the
matrix denominators. In physical units $|u_i|,|v_i|<1/3$ and $0<t<1$.
A nonzero-state accumulator is bounded by
$(1+4/9)32768+2049<2^{16}$ codes including the largest half-step bias.
Whole-code biases are confined to zero-state probes below 32,769 codes.
Thus the scaled sums fit signed 64 bits. The integer guard rounds up
when twice the magnitude remainder plus the quotient's parity exceeds
the denominator.

The comparison covers **105,601 records, 308,483 Q15 coordinates and
105,601 affine codes**, including sign and pre-saturation branch flags.
Zero ULP means exact agreement in the output code lattice. The timed C
loop checks both point eigenvalues, the box maximum, the binding cycle
inequality and the complete state and readout for each prepared record.
It folds every output into a checked checksum. Timing excludes decoding,
I/O, subdivision, graph discovery and simulation. The untimed comparison
checks the actual bytes in each build.
