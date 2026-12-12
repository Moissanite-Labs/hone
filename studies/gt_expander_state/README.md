# What can a two-byte group register remember?

The **26-byte A8 stream** separated every one of the 32,640 distinct two-byte
swaps and every one-byte substitution. The streaming step took **4.13 ns/byte
at p95** on the measured CPU. Yet the hex words `0d05` and `0a07` already
collide. Both findings concern the same generator table.

The [C run](kernel.csv) tests equality of full states. The [neural run](neural.csv)
tests whether a trained model can use a summary to answer a query. The A8
model got **286/288** held-out long-stream answers right. It also retained
**59,136/59,136** answers on the [original tasks](../latent_core/README.md),
where it still uses protected registers and a spill stack.

## Streaming results

Each arm has seven lags and nine latest-write hash slots with occupancy
bits. HX03 also updates five slots at byte mod 5. The other arms preserve
the first five bytes. The suffix `ABCDEFGIL` covers all nine hashes and all
five residues and fills the entire lag window. It erases all 256 tested
header differences in HX03 after one, eight and 64 repetitions. All the
first-five arms retain these differences, regardless of their accumulator.

For the middle edits, both streams start with `HONE4` and end with the
same nine-byte wipe. Each row counts equal final states. The last two
columns are measured on complete byte updates, including the slot writes.

| Register | Bytes | Swaps / 32,640 | Substitutions / 32,640 | Median ns/B | p95 ns/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| HX03 | 24 | 32,640 | 32,640 | 2.95 | 3.17 |
| HX04 sum | 24 | 32,640 | 0 | 3.70 | 4.20 |
| XOR8 | 24 | 32,640 | 0 | 3.81 | 4.14 |
| CRC16 | 26 | 0 | 0 | 4.17 | 4.56 |
| FNV16 | 26 | 1 | 0 | 3.86 | 4.12 |
| PSL(2,7) | 24 | 688 | 89 | 2.57 | 2.82 |
| **A8** | **26** | **0** | **0** | **3.77** | **4.13** |
| A12 | 28 | 0 | 0 | 114.33 | 120.98 |

* **S3** XORs a nonzero byte and its own polynomial remainder into the
  middle of a stream. Linearity cancels the change for each matching
  CRC-8, CRC-16 or CRC-32 in all 1,024 trials per width. The unreflected
  polynomials have low bits `07`, `1021` and `04c11db7`.
* **S4** flips the top bit of two symbols. Odd multiplication preserves
  the difference $2^{w-1}$ modulo $2^w$, so the second toggle cancels
  the first. The matching modular sums, XOR and FNV variants collide in
  all 2,048 trials per width. At 16 and 32 bits this requires **full-word
  injection**. The rows ending in `-word` take two such steps, with
  big-endian bytes in the windows. The ordinary byte-wise FNV16 and FNV32
  controls had **0/2,048** collisions on the corresponding serialized
  inputs. Only FNV32 uses the standard full 32-bit constants.
* A8 and A12 had zero collisions on every sampled S3 and S4 suite. There
  are accidental collisions outside those samples. In D+ below, among
  all 16,711,680 eligible three-byte windows, A8 loses 788 CRC16 changes
  and 866 word-MSB changes. The [oracle](exact_q_gt.py) counts these by
  matching $(X'Y')^{-1}XY$ against $Z'Z^{-1}$.

The [C11 header](csrc/gt_state.h) exposes zero-initialized states. Build
one shared `gt_a8_table` with `gt_init_a8` before use. Its 72,512 bytes
on this ABI encode the action on the 70 possible position sets holding
values 0 through 3 and the two induced orderings of four entries. All
$70\cdot24^2$ codes fit in a uint16. Only the even half is reachable.
The 23-byte common prefix plus an explicit reserved byte and this index
take 26 bytes. PSL uses a 43,008-byte read-only transition table. A12
composes directly and packs the even permutation by dropping the low bit
of its lexicographic rank. Each adjacent pair differs by one swap. The
parity requirement selects the right member when unpacking.

The [benchmark](csrc/gt_state_bench.c) runs on one CPU thread, with 64
interleaved independent streams of 4,096 bytes. It uses the same inputs
for every arm, reverses arm order on alternate trials, warms up twice
and reports the median and nearest-rank p95 of 21 process CPU timings
per arm. Table setup and input generation are excluded. This measures
throughput across streams. A single dependent stream can have a different
cost. The recorded host used an i9-11900H and GCC 16.2.1.

## What the certificates guarantee

The construction uses the [Golden–Thompson matrix rounding estimate](https://github.com/1337isnot1337/solved-conjectures/blob/4480a4d4a64d9e7940429b6200fd5cc80c02d958/results/permutation-group-expanders/rounding.md)
with $\theta=1$. For $q$ binary choices and dimension $d$, truncate
$\mathrm{tr}(e^B+e^{-B})$ at $D=6q+4+\lceil\log_2(2d)\rceil$.
Both choices are scored with the common factor $D!\,s^D$ for denominator
$s$. This leaves only integer operations. The smaller score wins and
each step checks the trace envelope with an allowance for Taylor error.
These are finite block choices. The final bounds follow independently
from integer walks.

* [Symmetric construction](symmetric.py) pairs inverse orbits and
  involutions in equal-size alternatives. It rounds the complement,
  whose sum on the orthogonal complement of constants is the negative
  of the selected sum. The outputs on S4, A5, S5, PSL(2,7) and A6 have
  18, 38, 70, 88 and 256 generators. The PSL byte multiset gets its own
  walk check. All six have nonconstant absolute eigenvalues at most 1/4.
* For A8 and A12 the deterministic candidate pool contains one cycle
  per subgroup. Eight choices between disjoint 32-element blocks round
  the signed discrepancy from the pool mean. Each step adds the difference
  of the block sums divided by 64, with one of two signs. The Hermitian
  dilation of $U$ has even trace $2\,\mathrm{tr}((UU^*)^j)$ at power
  $2j$. A8 scores the point action and its exterior square together
  (dimensions $8=1+7$ and $28=7+21$). A12 scores its point action.
* For the **full A8 regular action**, alternate the generators and
  inverses for six steps from the identity. Summing the squared endpoint
  counts gives $W_{12}(e)$ by reversing the second half of the walk.
  With $k=256$, the exact check is
  $4^{12}(20160\,W_{12}(e)-k^{12})\le k^{12}$. The parenthesis is
  the sum of twelfth powers of the unnormalized nontrivial singular
  values, so **every normalized singular value off constants is at most
  1/4**. The walk uses 256 sparse translations, avoiding a dense
  20,160 by 20,160 matrix. Symmetric walks use the same argument.
* For **A12**, the 1/4 check covers the 12-point action. The full
  regular action has a weaker certified Gram gap of at least
  $11/2621440$. For each of the 220 triples the oracle finds a different
  pair of generators with $(a^{-1}b)^r$ a three-cycle on that support
  for $r\le4$. Reversing each pair supplies the other orientation.
  Thus the Gram walk generates the whole group. To see the quantitative
  bound, write $E(g)=\|f-U_gf\|^2$. A product of $m$ factors costs at
  most $m$ times the sum of their energies by telescoping and Cauchy–Schwarz.
  Every even permutation on 12 letters needs at most ten transpositions.
  Pairing them gives at most ten three-cycles. Conjugate uniformly to
  make each factor uniform over three-cycles, then average over the group.
  The uniform group energy is at most 100 times the uniform three-cycle
  energy. Each selected power costs at most 16 times its difference's
  energy. Averaging all $256^2$ differences therefore gives a Gram gap
  of at least $440/(100\cdot16\cdot256^2)$.

The [integer counts and generators](cert_summary.json) and [C tables](tables.h)
are regenerated together. SHA-256 orders candidates reproducibly. It
does not process streaming inputs.

## Exact limits

The [smallest nonabelian simple groups](https://people.maths.bris.ac.uk/~matyd/GroupNames/Si.html)
have orders 60, 168 and 360. With all 168 states available, the sharp
minimum number of colliding byte pairs is **88**, attained by 88 doubletons
and 80 singletons. Requiring nonidentity generators leaves 167 choices,
raising the minimum to **89**. The PSL table attains that bound. A6
already permits injection at two bytes. This is a width bound for a
single nonabelian simple-group register.

Each A8 generator is a seven-cycle with one fixed point. A commuting
permutation fixes that point and is determined by the image of any point
in the cycle, so it is a power of the cycle. There are
$8\cdot6!/6=960$ such subgroups. Selecting different prime-order subgroups
prevents commuting pairs. The same argument works for eleven-cycles
in A12. Cancellation on both sides preserves these distinctions under
any common prefix and suffix.

**S6** searches equal-length positive words breadth first. At length two
it meets $Q^{-1}P$ against $YX^{-1}$ to solve $PX=QY$. The budget counts
evaluated group keys including single letters. The benchmark replays the
witnesses through the full state with the fixed header and suffix.

| Group | Order | Minimum length | Keys | Equal products in hex |
| --- | ---: | ---: | ---: | --- |
| PSL(2,7) | 168 | 1 | 168 | `00` and `a7` |
| A8 | 20,160 | 2 | 521 | `0d05` and `0a07` |
| A12 | 239,500,800 | 2 | 4,945 | `1f16` and `1638` |

These registers cannot authenticate messages or replace a cryptographic
MAC. Expansion describes mixing, and short word relations still exist.
A depth-$d$ stack of four-valued words has $4^d$ distinguishable prefixes
because a future mask can select the first position where any two differ.
When $4^d>|G|$, a register alone must merge some such pair. This
Myhill–Nerode argument rules out exact selective retrieval from that
register. The original C/C+ path retains its $O(d)$ protected SpillStack.

## Learnable readout and parallel scan

The [PyTorch study](neural_study.py) doubles the scan offset at each
step. For the right action it composes windows with
`left.gather(-1, right)`. This gives all prefixes in $O(\log T)$
parallel stages, $O(T\log T)$ work and $O(T)$ intermediate storage for
a fixed batch and alphabet action. The byte counts above describe the
C stream, separately from batched tensor storage.

**B+** uses the original four-node graph with two edge colors. After
the eight valid records, 64 conflicting writes revisit every address.
The target follows the original graph for $T$ steps. Both Slots-8 and
Cayley-Hybrid use first writes and evaluate the learned router and cell
once per edge. The scan composes their predicted four-node maps in walk
order, including any errors. The sum, XOR, CRC and FNV arms see the same
first-write graph, start node and a terminal register of the instructions.
B+ measures this architectural difference. It does not isolate A8.

**D+** asks which of four shuffled streams equals a query. The three
foils swap two unequal middle bytes, XOR the CRC16 generator
`01 10 21`, or XOR `80 00 80` at the same even offset. Each of the
five streams has $T$ bytes followed by 64 bytes cycling through
`ABCDEFGIL`. `FNV16-word` consumes big-endian pairs and pads a trailing
byte with zero, so the word-MSB foil cancels inside it. The byte-at-a-time
`FNV16` arm matches the C benchmark's byte-wise update and serves as a
same-width 16-bit control that is not defeated by that word-specific foil.
Each targeted summary (`Z256`, `XOR`, `CRC16`, `FNV16-word`) ties at
least one foil with the answer, making those positions indistinguishable
given only the summaries. The slot control preserves the first eight
bytes. Each register arm feeds four bitwise distances between the terminal
summaries into the same type of learned cell and four-way head. Only the
A8 arm uses the seven-cycle table here. The optional A12 path uses the
same scan.

CoT and GRU use their original graph decoders. For retrieval, each
encodes all five streams separately. CoT also writes a two-bit tape,
trained to copy the low bits, and retains the original byte embeddings.
A learned projection scores the four L1 distances between terminal
representations. These are parameter-matched comparisons with different
routing, memory, supervision and compute costs. In particular, a raw
equality check on the input bytes would solve D+ directly.

### Counts and gates

All models start from the corresponding original training procedure at
seeds 17, 29 and 43. Adaptation uses two passes over lengths 8 through
32 with 32 examples per update. Training includes the D+ foils. The 64
extra writes are held out. In development, adaptation alone damaged
legacy retention. The reported register models rehearse A and C at
depth six with loss weight ten. All controls also run with shuffled
training targets. We save counts only.

Each new ID column pools 1,200 answers. Each new OOD column pools 144
answers, with 16 per seed at each length 64, 256 and 1,024. Pooled OOD
and shuffled OOD weight B+ and D+ equally.

| Model | Parameters | ID B+ | ID D+ | OOD B+ | OOD D+ | Pooled OOD | Shuffled OOD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CoT | 30,896 | 26.25% | 34.67% | 21.53% | 26.39% | 23.96% | 26.39% |
| GRU | 31,144 | 23.83% | 33.33% | 22.92% | 28.47% | 25.69% | 24.31% |
| Z256 | 30,012 | 27.75% | 35.42% | 30.56% | 29.17% | 29.86% | 28.12% |
| XOR | 30,012 | 27.17% | 37.17% | 34.03% | 31.25% | 32.64% | 28.47% |
| CRC16 | 30,012 | 26.75% | 49.50% | 35.42% | 47.92% | 41.67% | 29.86% |
| FNV16-word | 30,012 | 26.42% | 50.33% | 32.64% | 48.61% | 40.62% | 26.39% |
| FNV16 | 30,012 | 27.50% | 88.42% | 36.11% | 89.58% | 62.85% | 33.33% |
| Slots-8 | 30,012 | 100% | 52.33% | 100% | 23.61% | 61.81% | 27.08% |
| **Cayley-Hybrid** | **30,012** | **100%** | **99.67%** | **100%** | **98.61%** | **99.31%** | **34.38%** |

The [gate calculation](report.py) checks 95% on each task by seed and
by length, and a pooled lead of 35 percentage points over the targeted
controls (CoT, GRU, Z256, XOR, CRC16 and FNV16-word). Cayley-Hybrid led
CRC16 by **57.64 points** pooled and Slots-8 by **37.50**. On D+ alone
its **50.00-point** lead over `FNV16-word` (98.61% vs 48.61%, 142/144 vs
70/144) is specific to that word-injected foil; against the matched-width
byte-wise `FNV16` control (129/144, 89.58%), Cayley-Hybrid led by
**9.03 points** on D+ and **36.46 points** pooled across B+ and D+
(per-seed pooled leads 37.50, 32.29 and 39.58 points, with seed 29
below the 35-point per-seed gate margin used for the targeted controls).

* B+ scored 144/144. D+ scored 47/48, 47/48 and 48/48 in increasing
  length order. Two individual D+ cells scored **15/16** (93.75%),
  seed 29 at 64 and seed 43 at 256. Each of the 144 long queries had
  a unique A8 match, so both errors arose at readout.
* Shuffled D+ scored **58/144** (40.28%), above the 25% uniform baseline.
  Even without useful labels, the fixed features retain equality information.
  This pilot supports separation on these structured inputs. It cannot
  establish a general advantage on unconstrained retrieval.
* The same adapted Cayley-Hybrid answered every original A, A+, B, C
  and C+ probe correctly, including the extended stack sweep. The original
  results file is unchanged.
* The [CPU Inductor check](compile.json) covers the trained D+ forward
  pass at shape 8 by 5 by 128. It produced one full graph, zero breaks
  and maximum absolute logit error $1.20\times10^{-7}$ or less. The
  [tests](../../tests/test_gt_expander_state.py) independently compare all
  prefixes on both eight and twelve points with serial composition.

## Reproduce from the repository root

Use a CPU-capable PyTorch installation with NumPy and pytest. The oracle
uses the system Python standard library. The test suite rebuilds both
artifacts in the corresponding interpreter mode, compiles the strict C11
benchmark and runs a live full-graph check. The three-mode check reuses
the recorded training matrix. To rerun training, use the last command.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 WEIGHTS=0
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1
study=studies/gt_expander_state
python_cpu="$HOME/.venvs/aletheia-gpu/bin/python3"
out=$(mktemp -d)
/usr/bin/python3 -I -B "$study/exact_q_gt.py" --check
/usr/bin/python3 -I -B "$study/report.py"
cc -std=c11 -O3 -Wall -Wextra -Werror -pedantic "$study/csrc/gt_state_bench.c" -o "$out/bench"
"$out/bench" > "$out/kernel.csv"
cc -std=c11 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined \
  -fno-omit-frame-pointer -fno-sanitize-recover=all "$study/csrc/gt_state_bench.c" -o "$out/san"
"$out/san" --check
"$python_cpu" -I -B -m pytest -q
"$python_cpu" -I -O -B -m pytest -q
"$python_cpu" -I -B -W error -m pytest -q
"$python_cpu" -I -B "$study/neural_study.py" --compile
"$python_cpu" -I -B "$study/neural_study.py" > "$out/neural.csv"
```
