# Which state does the walk act on?

A register holding a permutation of three letters and a register holding
the image of one letter can read exactly the same sequence of swaps. The
gap certificate changes when we discard the other two letters. In this
example it actually gets sharper, because the full register carries a sign
mode which the smaller one cannot see.

Run `python3 -I -B gap.py` for the bounds. [The tests](test_gap.py) check
attainment separately, using the action on vertices. All entries below are
in units of the unnormalised Laplacian.

| Action | Weyl | Cheeger | Lower endpoint alone | Upper endpoint alone | Both | Actual gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coupled binary product | 0 | 16/7 | 12 | 12 | **16** | 16 |
| Regular action on six permutations | 3 | 25/27 | 3 | 15/4 | **27/5** | 6 |
| Schreier action on three cosets | 3 | 4/3 | 3 | 5 | **6** | 6 |

## The direction of the inequality

Group the generators into pairs of involutions with permutation matrices
$A_c,B_c$. Put $D_c=2I-A_c-B_c$, $L=\sum_c D_c$ and let $G_c$ subtract the
mean on each orbit of the pair. Thus $D_cG_c=G_cD_c=D_c$. Write $P$ for
global mean subtraction. On each orbit verify

$$
gG_c\preceq D_c\preceq MG_c,\qquad 0<g\le M.
$$

[The checker](gap.py) uses rational Schur complements on at most six
vertices. A zero pivot requires a zero row. The two factors below commute
within a pair, regardless of how different pairs interact, so

$$
(D_c-gG_c)(MG_c-D_c)=(M+g)D_c-D_c^2-gMG_c\succeq0.
$$

For any vector $x$, set $S=\sum_c\|G_cx\|^2$,
$m=\langle x,Lx\rangle$ and $T=\sum_c\|D_cx\|^2$. Summing gives

$$
g\le C=\frac{mM-T}{MS-m}\quad (MS>m).
$$

This ratio bounds the **local** lower endpoint from above. To bound the
**global** gap from below, keep the inequality before division and solve
for the energy $m$. If $\sum_cG_c\succeq sP$ and
$\sum_cD_c^2\succeq tP$, then

$$
\lambda_2(L)\ge\frac{gMs+t}{M+g}.
$$

The two individual controls follow from $D_c\succeq gG_c$ and
$MD_c\succeq D_c^2$. The combined result beats both $gs$ and $t/M$
precisely when $g^2s<t<M^2s$. The tests hit both boundaries by pairing
each nonzero two-bit XOR mask with the identity. Then $D_c=2G_c$,
$s=2$ and $t=8$. Taking $(g,M)=(2,3)$ ties the lower control at 4,
while $(1,2)$ ties the upper one at 4.

Equality in the combined gap bound requires a mean-zero mode
attaining both aggregate minima with each local component supported on
the two endpoints.

Weyl here sums the individual second eigenvalues. A disconnected block
contributes zero. For connected blocks the checker verifies that the
local lower endpoint is attained. The Cheeger control is $h^2/(2d)$
where $d$ counts the generator stubs, **including loops**, and $h$ is
the minimum outgoing cut weight per vertex over sets of size at most
half the graph. Only this small control enumerates cuts. For the lazy
uniform walk $I-L/(2d)$ divide each gap by $2d$. This gives a contraction
rate on mean-zero functions for random input. It says nothing about
collisions under a chosen input sequence.

## Why these three certificates work

The moment checks use
$D_c^2=6I-4(A_c+B_c)+A_cB_c+B_cA_c$. They verify the following operator
identities entry by entry without a global eigensolve.

* **Binary product.** On $(\mathbb Z/2)^3$, pair consecutive XOR masks in
  the cyclic list $1,2,4,3,6,7,5$. Every pair generates two square cosets
  with local endpoints $(2,4)$. Each nonzero mask appears twice as a
  generator and once as a pair sum, hence $\sum G_c=6P$ and
  $\sum D_c^2=48P$. Here $L=16P$. For a difference of two vertex
  indicators, $(S,m,T)=(12,32,96)$ gives $C=2$.
* **Regular action.** Take all three unordered pairs of the three
  transpositions of $S_3$. Each pair generates a six-cycle with endpoints
  $(1,4)$. Writing $v$ for permutation sign and $R=vv^\top/6$,
  $\sum G_c=3P$ and $\sum D_c^2=15P+33R$. In fact $L=6P+6R$.
  A difference of two even permutation indicators yields $(6,12,30)$
  and $C=3/2>1$, explaining the slack. On $v$, all active components
  sit at the upper endpoint. Here $(18,72,288)$ gives $0/0$ and the
  checker refuses the ratio. The undivided inequality still holds.
* **Schreier action.** On $S_3/S_2$, with $S_2$ the stabiliser of one
  letter, each pair gives a three-vertex path with endpoint loops.
  Its nonzero spectrum is $1,3$. The moments reduce to $3P$ and $15P$
  with $L=6P$. Using the regular cap of 4 still certifies $27/5$.
  The sharp cap of 3 recovers 6. Substituting 2 would falsely give 7,
  which is why the local upper check precedes every use of the formula.
