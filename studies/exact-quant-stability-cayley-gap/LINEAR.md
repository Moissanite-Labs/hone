# Certifying the interval between samples

## A small general verifier

[schur.py](schur.py) expands $\det(zI-A)$ by signed principal minors.
For radius $r$ write $p(rz)=\sum_{j=0}^n a_j z^{n-j}$. Form lower triangular
Toeplitz matrices $U,V$ with first columns $(a_0,\ldots,a_{n-1})$ and
$(a_n,\ldots,a_1)$. The real [Schur–Cohn criterion](https://doi.org/10.1017/S0013091500004806)
requires $UU^\top-VV^\top\succ0$. For interval evaluation we use the
equivalent recursion. Check $|a_n|<|a_0|$, then replace the coefficients by

$$
b_i=a_0a_i-a_na_{n-i},\qquad 0\le i<n.
$$

Indeed subtracting the reversed polynomial times $a_n$ from the original
times $a_0$ removes a factor of $z$. The strict modulus comparison on
the unit circle preserves the outside root count by Rouché's theorem.
Any unit roots factor out of both polynomials first. If $|a_n|>|a_0|$,
the product of root moduli already exceeds one.

At a point, equality is ambiguous. For instance $2z^2-5z+2$ has roots
$2,1/2$. If no root is outside and the product has modulus one, every
root must lie on the circle. [The tie check](schur.py) tests reciprocal
symmetry and positive semidefiniteness of the Toeplitz form of Newton
sums. Its quadratic form pairs each root $z$ with $1/\bar z$. A pair
off the circle gives a negative direction by polynomial interpolation,
even with repeated roots.

`certify(matrix, box, margin=None, depth=12)` takes a function that encloses
all matrix entries on interval arguments. Use only exact integers,
`Fraction` and the implemented interval operations. This example can be
run from the study directory.

```python
from fractions import Fraction as Q
from schur import Interval, certify

def shear(x):
    return [[x, 2], [-Q(1, 8), -x]]

print(certify(shear, [Interval(-Q(1, 2), Q(1, 2))], margin=Q(1, 4)))
```

A cell passes only if every pivot is strict at $r=1-\delta$ throughout
the cell. With automatic margins, a strict interval proof at radius one
allows successive halvings of $\delta$ until the test passes by continuity.
Earlier leaves remain covered when the common margin decreases. Otherwise
the verifier tests the midpoint at radius one and bisects a longest axis.
A strict violation yields an interior rational witness. If a leaf remains
unproved at the depth budget, the answer is `unresolved` unless another
cell supplies a witness. This includes contact with the unit circle and
can include stable families with insufficient margin. The factorial
minor expansion is intended for small blocks.

## Reducing the three feedback pencils

Here $U=2^{21}$ again. On the entire [screen input domain](README.md)
we have $|u|,|v|\le13/32$, $d=k^2-u^2-v^2>0$, and for dimensions
three and four the constant term $c$ satisfies $-1/2<c<0$.
The following tests hold for $1-1/(8U)\le r\le1$.

| States | Strict disc test | Score at $r=1$ |
| ---: | --- | --- |
| 2 | $d<r^2$ | $d$ |
| 3 | $dr^4+c^2<r^6$ | $d+c^2$ |
| 4 | $dr^2-c<r^4$ | $d-c$ |

For the cubic, the first Schur step gives
$(r^6-c^2)z^2-cdrz+dr^4$. The middle coefficient is smaller in
magnitude than $dr^4$ since $|c|<r^3$, leaving the product test.
For the quartic put $w=z^2$ and apply the quadratic Jury inequalities to
$r^4w^2+dr^2w+c$. The binding one is the value at $w=-1$.
Thus a score above one proves a strict escape. A maximum at most
$1-1/U$ proves the claimed margin since
$(1-1/(8U))^6\ge1-6/(8U)>1-1/U$.

These scores are concave quadratics. For three and four states they become

$$
\frac{64k^2}{63}-u^2-\frac{(63v-k)^2}{4032},
\qquad (k+1/8)^2-u^2-(v-1/8)^2 .
$$

[The C bisector](screen.c) computes the maximum by distance to the
stationary point along each axis. It scales by $4032U^2$ to use signed
64-bit integers. The largest positive term is below $2^{57}$. Alternating
axes for at most 32 splits keeps the midpoints integral in units $1/U$.
[The Python oracle](pencils.py) clamps the stationary point to the cell
and reconstructs the characteristic polynomial from the matrix there
and at the midpoint. The C and Python implementations exchange no code.
The maximum alone can detect the presence of an escape in these examples.
Bisection produces a strictly interior dyadic witness even if a maximiser
lies on a face.

## What the margin controls

For each fixed realisation take $q=1-\delta/2$. On $|z|=q$, every
factor in $\det(zI-A)$ has modulus at least $\delta/2$. If $B$ bounds
the absolute entries of $A$ on the box, the adjugate formula and the
contour integral for $A^j$ give

$$
\|A^j\|_\infty\le K q^j,\qquad
K=n!(1+B)^{n-1}(2/\delta)^n.
$$

Consequently $s_{j+1}=As_j+b_j$ has input gain at most $K/(1-q)$
in the sup norm. The equivalent norm
$\|v\|_A=\sup_{j\ge0}q^{-j}\|A^jv\|_\infty$ makes the fixed update
globally $q$-contractive. Its dependence on $A$ matters for
[Hone's halting envelope](../../lean/HoneCore/ContractiveRefinement.lean).
Using this $q$ directly with a Euclidean residual would require further
norm control.

In the stable two-state control, take $v=0$ in the matrix parameters and
alternate $u=1/8$ and $u=-1/8$. [Two steps](test_schur.py) multiply
$(1,1)$ by $-(k+1/8)^2$, whose modulus exceeds one. Even a uniform
spectral margin across frozen weights permits growth under switching.
