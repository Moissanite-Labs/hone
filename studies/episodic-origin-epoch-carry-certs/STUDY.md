# Exact Origin, Epoch, and Carry Certificates for Episodic Memory

Spherical episodic memory fails in three quiet ways, and each failure is
structural rather than a matter of tuning. The starting points are the
open walls named Hole-5, the key-EMA drift, and Hole-6/7 in
`knihalani/nanodisco` (MIT), which is prior art for the diagnosis; the
cures below are proved here in exact rational arithmetic and checked by
two independent implementations plus a formal proof.

## The origin singularity and a bounded-gain cure

The naive spherical normalisation divides by the root-mean-square of the
residual plus a small epsilon, so near the origin its gain approaches
one over epsilon and reaches exactly `1000` at the origin for
`epsilon = 1/1000`. At a residual of `1/1000000` the gain is still
`1000000/1001`, well above `500`, which means vanishing-contrast noise
is amplified roughly a thousandfold onto the sphere before anything
downstream has a chance to judge it. The cure replaces that division
with a Morozov-regularised gain, `1 / sqrt(r^2 + tau^2)` in squared form,
with exact rational `tau = 3/50`, so the squared gain is at most
`2500/9` and the uniform Lipschitz bound is `50/3` everywhere, including
at the origin itself. The Cayley step `2r / (1 + ||r||^2 / tau^2)` is
bounded by the same arithmetic: its gain at the vanishing band is
exactly `8/13`, below `2`. Because both operators are positive scalars,
the signal-to-noise direction is preserved exactly before quantisation,
which the oracle checks by cleared-denominator cosine equality.

On the delayed-needle benchmark of `328` vanishing-contrast episodes,
the naive operator flips the dominant coordinate in all `328` episodes
after saturation and quantisation, while the regularised operator flips
none, a `100%` reduction that clears the `90%` gate. Retention rises
from `0` of `328` to `328` of `328` with no regression on the dense
high-contrast band, where both operators retain `240` of `240`.

## Epoch-stamped binding with isometric Walsh-Hadamard keys

A FIFO episodic buffer poses a second problem when slots written under
one key epoch are read under a drifted exponential-moving-average epoch:
inner products decay by a factor such as `(3/4)^8 = 6561/65536` at age
eight, and stale slots contaminate fresh reads. The cure stamps every
slot with its write epoch and seals the read, accepting a slot only
when the write and read epochs agree exactly. In the `64`-slot test
with a read at epoch `63`, the doorbell rejects all `63` stale attempts
and accepts the single fresh slot, while a naive reader accepts every
stale slot.

Binding itself must not add distortion, so the key is a Walsh-Hadamard
row of signs `+1` and `-1`, applied elementwise. All `56` rows across
sizes `8`, `16`, and `32` have squared norm equal to their length, all
`644` row pairs are exactly orthogonal, and `28` exact test vectors
satisfy the isometry identity `||Hx||^2 = n||x||^2` with zero cross-talk.
Unbinding with the same key returns the value exactly, and binding
preserves inner products because every key entry squares to one. A
small integer Gaussian-like matrix breaks the ratio by an exact factor
of `23/8` on the first basis vector, which shows that the isometry check
has teeth and is not vacuous.

## Continuous Schur-Cohn carry across chunk boundaries

Resetting recurrent carry to zero every `20` steps silently erases any
credit that must travel further, so a needle written at step zero
contributes exactly `0` at horizons `32`, `64`, and `128` under chunk
truncation. The cure carries state continuously under a certified
contraction, here `lambda = 1/2` with margin `delta = 1/2`, so the
needle credit is exactly `1/4294967296` at horizon `32`,
`1/18446744073709551616` at horizon `64`, and
`1/340282366920938463463374607431768211456` at horizon `128`, never zero.
Under constant unit input the carry stays within the bound
`M / delta = 2` at all `129` checked steps, which is the geometric
stability that an uncertified `lambda` at or above one cannot offer.

## Forged certificates, formal proof, and reproduction

Seventy-two forged certificates are presented to the verifiers: stale
epochs passed off as fresh, non-isometric binding scales, unstable
carries with `lambda >= 1`, origin blowups with `tau = 1/1000` claimed
as uniformly bounded, and horizons off by one. All `72` are killed and
there are no false accepts. The formal development in
`lean/EpisodicOriginEpochCarryCert.lean` proves the squared Morozov gain
bound and the Cayley bound, the `500x` naive origin witness, Hadamard
isometry at sizes `2`, `4`, and `8` with orthogonality witnesses,
doorbell soundness and completeness, the geometric-sum identity, both
integer and cleared-denominator rational carry stability
`(q - p) * H_n <= u * q^n` (specialising at `lambda = 1/2` to
`H_n <= 2^n`, so `h_n <= 2` for all `n`), and exact rational continuous
credit versus chunk-truncation loss at horizons `32`, `64`, and `128`,
for `40` theorems in the certificate namespace whose printed axiom lists
are all `40/40` empty under `leanchecker --fresh`.

Run `./check.sh` from this directory to rebuild everything. The Python
oracle uses only integer and rational arithmetic with an explicit
integer generator, the C verifier recomputes every check independently
in C11 with explicit widening casts, exact 256-bit carry arithmetic, and
no embedded expected results, and both emit the byte-identical
`certificate.json` that is committed here. The C benchmark runs exact
certificate predicates inside the loop (`--bench`) and exceeds twenty
million checks per second on the machine used for this study, and the
sanitizer build runs clean.
