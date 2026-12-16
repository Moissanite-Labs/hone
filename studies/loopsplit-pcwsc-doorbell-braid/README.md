# Looping a layer without lying to yourself

A tied layer that runs twice is not the same layer twice. The second pass
reads different activations, it writes to different cache slots, and its
rounding errors arrive on top of the first pass's errors rather than
instead of them. This study puts four guards that are usually argued for
separately into one exact certificate, because in a looped stack they fail
together or not at all: split loop projections with untied per-loop cache
slots, a dual-pass Hessian with ridge damping, a doubly stochastic mixing
matrix held in scaled integers, and a doorbell sequence that proves which
pass a slot belongs to.

Everything here is synthetic and exact. The Python oracle uses integers
and rational numbers only, and the C11 verifier recomputes the same
decisions in integer arithmetic, so agreement between them means the
checks themselves were implemented twice, not that a real model was run.
No weights were downloaded and nothing here is a perplexity claim.

## The configuration under certificate

One prelude layer, a three-layer core looped twice, and one coda layer
give five physical layers and eight logical cache slots. Core slots are
indexed by `cache_idx = prelude + loop * core + layer`, so loop zero and
loop one never alias. Each slot carries a doorbell sequence
`epoch * 65536 + physical * 16 + loop * 4 + 1`, which makes a stale read
and an epoch replay different, detectable events rather than two names
for the same shrug.

The persistent per-layer header is 24 bytes, little-endian, with no
padding:

| Bytes | Field |
| --- | --- |
| 0-3 | magic (`HLDB`) |
| 4 | version (`1`) |
| 5 | guard flags (all four set) |
| 6-7 | loop index, layer index |
| 8-9 | cache slot index |
| 10-11 | physical layer count |
| 12-15 | doorbell sequence |
| 16-19 | mixing denominator (`131072`) |
| 20-23 | damping scaled by `65536` (`4096`, i.e. `a = 1/16`) |

The joint Hessian is `H_eff = H_0 + (1/2) H_1 + (1/16) I`. In scaled
integers (the `H` matrices times 16, the whole expression times 64) the
verifier recomputes the claimed matrix entry by entry, then checks
symmetry and all four leading principal minors exactly, using the
fraction-free Bareiss algorithm: `[168, 24944, 3129984, 302266624]`, all
positive, so `H_eff` is positive definite. It also evaluates every
nonzero displacement in `{-1, 0, 1}^4`; the smallest quadratic form value
is `7/4`, again strictly positive.

The 4x4 stream-mixing matrix holds `65536` on the diagonal and the next
cyclic entry in each row, zero elsewhere. Every row and column sums to
exactly the denominator `131072`, so the doubly stochastic margin is
zero in scaled integers, with no floating-point tolerance to hide in.
Head pairing for the gated recurrence uses the modulo rule
`qh = vh % 16` over 32 value heads: zero mispairs, against 30 of 32 for
the contiguous grouping.

## Matched ablation, and where the guards interfere

The ablation quantises one synthetic 4x4 weight matrix on a `1/2` grid,
with sequential Hessian compensation where a guard is enabled. Every row
is scored under the same ground-truth second-pass covariance, and the
rollout score adds the mixing matrix applied to the quantisation error,
plus a stale re-read of the first-pass error when slots alias. Baseline
is plain rounding with an unguarded mixing matrix (row sums `5/4`) and
aliased slots.

| Variant | Rollout error | Gain vs baseline |
| --- | ---: | ---: |
| baseline (rounding, raw mixing, aliased) | 87575/16384 ≈ 5.3452 | — |
| dual-pass Hessian only | 80221/16384 ≈ 4.8963 | 8.40% |
| doubly stochastic guard only | 5075/1024 ≈ 4.9561 | 7.28% |
| doorbell only | 31775/16384 ≈ 1.9394 | 63.72% |
| single-pass Hessian, other guards on | 1717/1024 ≈ 1.6768 | 68.63% |
| full braid | 1283/1024 ≈ 1.2529 | 76.56% |
| over-damped (`a = 16`) | 2095/1024 ≈ 2.0459 | 61.72% |
| negative damping (`a = -2`) | 4717/1024 ≈ 4.6064 | 13.82% |
| unscaled rounding of the mixing matrix | 47639/32768 ≈ 1.4538 | 72.80% |
| aliased cache slots, joint calibration | 4481/1024 ≈ 4.3760 | 18.13% |

Three honest complications fall out of this. First, the doorbell is the
largest single guard by a wide margin, because a miscalibrated joint
Hessian (8.40% on its own) only pays off once the second pass is reading
its own slots. Second, over-damping actively hurts: at `a = 16` the
braid is worse than plain rounding with the doorbell on (2.0459 against
1.9394), so the damping is a real dial with a wrong end, not a free
insurance policy. Negative damping is worse still at the quantiser level
and is rejected outright by the positive-definiteness check before its
error numbers mean anything. Third, the joint Hessian trades a little
single-pass fidelity for rollout stability, with frozen error 799/1024
against 735/1024 for the single-pass calibration, and still wins the
rollout by a clear margin. Unscaled rounding of the mixing matrix, which
leaves row sums at `9/8`, sits between the full braid and the
doorbell-only row, which is exactly the quiet kind of damage a margin
check exists to catch.

## Verification

`braid.py` is the exact oracle and `braid.c` is a strict C11
(`-std=c11 -Wall -Wextra -Werror`) reimplementation. Both read the same
text fixture (`fixture.txt`, regenerated by `braid.py emit-fixture`) and
emit the same one-line canonical JSON, committed as `verification.json`
with SHA-256
`0c27b1721e47b2ea6131085eb36caf9ecc5b71ddd039d521f739c335168a3a16`.
The Python side was run three ways — `python3 -I -B`,
`python3 -I -O -B` and `python3 -I -B -W error` — with byte-identical
output, and there are no bare asserts to optimise away or to swallow a
failure. The C side was built at `-O3` and at `-O1` with
`-fsanitize=address,undefined`; both outputs match the Python bytes
exactly. AddressSanitizer and UndefinedBehaviorSanitizer report nothing.
The local script switches the leak detector off only because it cannot
run under the sandbox tracer used here; the verifier performs no heap
allocation, so there is nothing for it to find either way.

The mutant suite holds 60 cases in six families of ten: cache-slot
aliasing, stale and replayed doorbell sequences, mixing-matrix margin
breaks (including a negative entry and coarse-grid rounding), Hessian
damping and symmetry breaks (negative `a`, negative mixing weight,
over-damped claim, asymmetric claims), header corruption (magic,
version, flags, denominator, damping, slot index, truncated header),
and structural breaks (contiguous head pairing, dropped or duplicated
slots, wrong epoch or loop count). Both implementations reject 60 of
60, with zero false accepts.

Throughput was measured with the optimised C binary over 2,000,000
clean cases per run, three runs. The fast path performs 125 elementary
exact checks per case — each header field, slot formula, matrix entry
comparison and minor — so 2,000,000 cases perform exactly 250,000,000
checks. The median run on the author's machine reported 604,406,364
checks per second over roughly 0.41 seconds (about 4.8 million cases per
second). That rate is host-dependent: `run_checks.sh` asserts the exact
check count and the sink, and only prints the measured rate.
The full certificate path additionally enumerates all 80 displacements;
that is the path taken for `verify`, and the benchmark deliberately
excludes it.

Reproduce everything, including the ablation numbers above, with:

```sh
sh run_checks.sh
```

The script builds into a temporary directory and churns through the
three Python modes, the unit tests in `test_braid.py`, both C builds,
the byte comparisons and the benchmark.

## Scope

This is a certificate for a small synthetic configuration, and it should
be read as exactly that. The matrices, weights and schedules are exact
rational fixtures chosen so that each guard can be switched off and its
absence measured; nothing here trains a model, touches hardware, or
claims that these gains survive contact with real activations. What it
does establish is narrower and, I think, more durable: that the four
guards can be stated as exact integer checks over one shared header and
one shared slot table, that a C verifier can enforce them at speed
without floating point, and that combining them is not automatically
virtuous — over-damping and stale slots each punish the combination in
ways the individual checks are designed to catch before the damage is
silent.
