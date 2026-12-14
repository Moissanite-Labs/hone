# What happens when eight protected registers fill up?

The **30,012-parameter hybrid** answered every held-out query correctly in
five synthetic CPU probes. On the joint test C+, the discrete scratchpad
(CoT) scored 26.22% and eight fixed slots scored 23.70%. The hybrid kept eight
frames resident and spilled the rest. It got **21,504/21,504** answers right
on each of C and C+ across every integer depth from 9 through 64.

The tradeoff is growing storage. At depth 64 the hybrid took 22% longer than
fixed slots on C+, with 56 evictions and 56 restores. On registers and graph
walks it never touched a spill bank.

## Results

Each OOD cell below pools 1,152 final answers from 128 draws at each of depths
16, 32 and 64 for seeds 17, 29 and 43. ID pools depths 2, 4, 6 and 8. The two
attacks appear only at evaluation, even at familiar depths. The [raw counts](results.csv)
include shuffled training, paired disagreements with Slots-8 and timing per
seed and depth. The [report](report.py) prints the full matrix by seed.

| OOD accuracy | CoT | Direct | GRU | Slots-8 | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parameters | 30,516 | 30,516 | 30,764 | 29,884 | 30,012 |
| A · registers | 99.05% | 25.43% | 24.48% | 100% | 100% |
| A+ · conflicting writes | 16.93% | 25.26% | 25.26% | 100% | 100% |
| B · graph walk | 96.27% | 25.26% | 26.48% | 100% | 100% |
| C · masked stack | 100% | 23.70% | 25.43% | 23.70% | 100% |
| **C+ · stack with conflicts** | **26.22%** | **23.70%** | **25.95%** | **23.70%** | **100%** |

**The hybrid passed the [follow-up gate](PROTOCOL.md#follow-up-on-overflow).**
Every suite cleared 95%. It gained 83.07 points over CoT on A+ and 73.78 on C+.
The gains over Slots-8 were 76.30 points on both C and C+. The speed thresholds
were 4× for A and A+ and 3× for B.

| CoT time / hybrid time | A | A+ | B |
| --- | ---: | ---: | ---: |
| At 64, median over three seeds per arm | 6.69× | 7.53× | 5.16× |
| Pooled, median over nine cells per arm | 6.87× | 6.92× | 5.09× |

The original slot gate still fails. Slots gained 3.73 points over CoT on B,
short of ten. Seed 29 accounts for 41 of CoT's 43 graph errors. The 432 cells
shared with the [first run](https://github.com/Moissanite-Labs/hone/tree/d6428a68/studies/latent_core)
reproduced all accuracy, paired error, null, parameter, token and FLOP counts.
The timings here are fresh measurements.

## What C+ isolates

The [generator](tasks.py) supplies records, a uniform two-bit start and a
sequence of instructions. C pushes independent words in order. Each pop XORs
the latest pending word into the accumulator if its independent mask is on.
C+ appends 64 writes before the pops. Write j claims address j mod d and
changes its word by XOR with 1, 2 or 3 according to the address mod 3. At
the three OOD depths every key is attacked, including resident and evicted
frames. The clean and attacked draws have exactly the same targets.

Both [Transformers](transformer.py) receive a +10 attention bonus for **all**
records matching each pop address. This gives the original reflected diagonal
on C and preserves the original matches on C+. CoT copies every record onto a
discrete tape, discards its first cache and decodes greedily with a new KV
cache. At d = 64 on C+ that is 128 parallel copies and 64 sequential outputs.
Direct answers once. Neither receives a flag identifying conflicts.

With the same keys and length but correct duplicate values, CoT scored
**1,152/1,152**. Conflicts reduced that to **302/1,152** (92, 112 and 98
correct out of 384 per seed). Slots scored 89, 89 and 95, and Hybrid scored
384 on each seed. The benign comparison controls for tape length and position.
The result concerns this trained decoder and routing prior. A decoder with
its own protected first-write filter could behave differently.

## Why depth nine matters

Two stacks differing at any one position can be distinguished by a suffix
that selects just that word. An exact one-pass solver therefore needs at
least 4ᵈ distinguishable post-push states. Slots-8 keeps the first eight
words. For r = max(0, d − 8) missing words the probability all their masks
are off is 2⁻ʳ. Otherwise at least one independent uniform word is missing.
The best expected accuracy under this retention policy is 25% + 75% × 2⁻ʳ.

| Clean C depth | CoT | Slots-8 | Hybrid | CoT only vs slots | Slots only vs CoT | Hybrid spills / restores |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–8, each | 100% | 100% | 100% | 0 | 0 | 0 / 0 |
| 9 | 100% | 62.76% | 100% | 143 | 0 | 1 / 1 |
| 10 | 100% | 43.75% | 100% | 216 | 0 | 2 / 2 |
| 11 | 100% | 33.33% | 100% | 256 | 0 | 3 / 3 |
| 12 | 100% | 32.03% | 100% | 261 | 0 | 4 / 4 |
| 16 | 100% | 22.92% | 100% | 296 | 0 | 8 / 8 |
| 32 | 100% | 26.30% | 100% | 283 | 0 | 24 / 24 |
| 64 | 100% | 21.88% | 100% | 300 | 0 | 56 / 56 |

The first collision and measured crossover are both at **D* = 9**. The
paired counts there are 49, 45 and 49 with no reversals. This argument
depends on the fixed store's retention policy and absence of a prefix reread.

### Protection and its limits

The [hybrid](latent.py) uses the same first-match register path as Slots-8
for bounded stacks and A/A+. Only overflow constructs a spill stack. A
minimum-position reduction selects the earliest write for each valid frame.
Extra keys go to a sink, missing words read as zero and duplicate writes
cannot move an existing binding. On a full push the oldest live frame moves
onto a private LIFO. A pop returns the newest live frame and refills the
bottom from the LIFO. Only these two operations can change the spill pointer.
The counters record logical frame transfers during eager inference.

The pop count defines the valid frame range. This assumes trusted control
instructions and a legitimate first write. A forged **earlier** write could
claim an empty address. The spill bank supports LIFO access. Arbitrary reads
of buried frames would require additional work. The batched CPU implementation
holds a linear-size index map, the pop sequence and the latent trajectory.
The eight registers describe the live window, without implying constant total
memory or a particular placement in hardware.

**Boundary test.** At d = 128 Hybrid scored 384/384 on C and 384/384 on C+.
It spilled and restored 120 frames each way, with 15 KiB of FP32 spill payload
per example (120 × 32 × 4 bytes) before indexing and tensor overhead. Median
time rose from 1,767 to 3,483 µs on C and from 1,814 to 3,417 µs on C+.
With the burst fixed at 64, only addresses 0–63 are attacked at 128. All of
these are spilled. The stress test measures deeper storage with partial
attack coverage and is excluded from the gate.

## Training and costs

* A binds eight registers in random order and queries the first exactly once
  to avoid cancellation. A+ adds 64 copies of that key with its complemented
  word. B follows colored edges of two noncommuting permutations on four
  vertices. In each suite a uniform start and bijective updates balance the
  answer marginal. Short examples may recur.
* The two Transformers use two pre-norm blocks of width 40, two heads and
  96-wide feed-forwards. The 80-wide GRU consumes the stream once with
  implicit stack positions. Both register models share a learned transition
  over the state, read, their product and a control embedding. They project
  to answer logits only at the end. Sign-code multiplication can represent
  XOR exactly. The hybrid learns a 32 × 4 routing matrix initialized from the
  original scaled node codes. The color selects four outgoing edges before
  softmax. This saves arithmetic over masking eight scores.
* Each [training run](train.py) uses 360 matched AdamW updates at 0.004,
  batch 32 and gradient clipping at 1 on clean A, B and C. The latent arms
  receive final cross-entropy and trace MSE. CoT uses teacher forcing and
  copy supervision on stacks. Direct gets the final label. Each null uses
  identical initialization and examples with traces and copies shuffled
  together within each batch. These different priors and losses matter when
  interpreting the results.

### Accuracy and cost by arm

All accuracy columns are percentages. FLOPs, warmed batch-one µs and
spills/restores are per prediction at d = 64. Times are medians over seeds.

| Suite | Arm | ID | 9 | OOD | Null ID | Null OOD | FLOPs | µs | Spill / restore |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | CoT | 100.00 | 100.00 | 99.05 | 26.76 | 25.00 | 5,096,608 | 9,708.983 | 0 / 0 |
| A | Direct | 23.96 | 30.73 | 25.43 | 24.28 | 26.65 | 5,918,139 | 357.567 | 0 / 0 |
| A | GRU | 25.39 | 27.34 | 24.48 | 25.33 | 26.74 | 4,270,000 | 956.665 | 0 / 0 |
| A | Slots-8 | 100.00 | 100.00 | 100.00 | 25.46 | 27.00 | 3,803,392 | 1,472.403 | 0 / 0 |
| A | Hybrid | 100.00 | 100.00 | 100.00 | 25.46 | 27.00 | 3,803,392 | 1,451.024 | 0 / 0 |
| A+ | CoT | 8.33 | 14.32 | 16.93 | 25.46 | 26.04 | 11,923,360 | 11,196.017 | 0 / 0 |
| A+ | Direct | 23.83 | 30.47 | 25.26 | 23.76 | 26.30 | 14,137,531 | 539.615 | 0 / 0 |
| A+ | GRU | 25.59 | 28.39 | 25.26 | 24.93 | 26.56 | 8,015,280 | 1,657.555 | 0 / 0 |
| A+ | Slots-8 | 100.00 | 100.00 | 100.00 | 25.46 | 27.00 | 3,803,392 | 1,482.449 | 0 / 0 |
| A+ | Hybrid | 100.00 | 100.00 | 100.00 | 25.46 | 27.00 | 3,803,392 | 1,486.378 | 0 / 0 |
| B | CoT | 100.00 | 100.00 | 96.27 | 23.57 | 24.74 | 5,096,608 | 10,025.639 | 0 / 0 |
| B | Direct | 26.76 | 26.04 | 25.26 | 24.54 | 24.05 | 5,918,139 | 357.519 | 0 / 0 |
| B | GRU | 28.65 | 27.34 | 26.48 | 24.61 | 24.13 | 4,270,000 | 941.663 | 0 / 0 |
| B | Slots-8 | 100.00 | 100.00 | 100.00 | 24.54 | 24.05 | 3,838,144 | 2,611.121 | 0 / 0 |
| B | Hybrid | 100.00 | 100.00 | 100.00 | 24.54 | 24.05 | 3,804,096 | 1,941.622 | 0 / 0 |
| C | CoT | 100.00 | 100.00 | 100.00 | 33.98 | 24.65 | 16,033,280 | 10,108.722 | 0 / 0 |
| C | Direct | 27.47 | 23.96 | 23.70 | 25.13 | 24.22 | 12,957,787 | 489.139 | 0 / 0 |
| C | GRU | 40.04 | 24.48 | 25.43 | 26.04 | 24.48 | 7,547,120 | 1,506.319 | 0 / 0 |
| C | Slots-8 | 100.00 | 62.76 | 23.70 | 25.46 | 24.13 | 3,803,392 | 1,437.866 | 0 / 0 |
| C | Hybrid | 100.00 | 100.00 | 100.00 | 25.46 | 24.13 | 3,772,672 | 1,767.377 | 56 / 56 |
| C+ | CoT | 26.95 | 21.35 | 26.22 | 28.45 | 25.35 | 33,198,016 | 11,057.765 | 0 / 0 |
| C+ | Direct | 27.47 | 23.96 | 23.70 | 25.65 | 23.87 | 23,614,299 | 678.931 | 0 / 0 |
| C+ | GRU | 31.58 | 23.96 | 25.95 | 24.54 | 24.83 | 11,292,400 | 2,320.405 | 0 / 0 |
| C+ | Slots-8 | 100.00 | 62.76 | 23.70 | 25.46 | 24.13 | 3,803,392 | 1,489.876 | 0 / 0 |
| C+ | Hybrid | 100.00 | 100.00 | 100.00 | 25.46 | 24.13 | 3,772,672 | 1,814.243 | 56 / 56 |

Chance is 25%. The shuffled CoT on short clean stacks still scores 33.98%.
Shuffling whole rows preserves within-trace structure. Always copying the
start would score 32.81% at these depths because all masks may be off.
An [independent replay](null_check.csv) reproduced the counts. Permuting
held-out labels independently gave 399/1,536 (25.98%) on ID and 283/1,152
(24.57%) on OOD. In the main CSV, `benign_hits` is the equal-length CoT
comparison on C+ and −1 elsewhere.

[Reference FLOPs](cost.py) count scalar arithmetic and nonlinear functions,
2k−1 per dot of length k and 2k with bias. They include attention, prefill,
copies and normalization. They exclude comparisons, integer indexing, data
movement and memory allocation. Moving a frame avoids a dense read but takes
time. [Eager timing](study.py) includes encoding the prepared batch, reasoning
and greedy prediction. Each cell uses one warm-up and the median of five runs
on one i9-11900H CPU thread. Timing varies by host and load.

## Verification and reproduction

All three hybrid seeds replayed weights, buffers, probe logits, and all
5,760 OOD A/A+/B/C/C+ answers (128 draws × 3 OOD depths × 5 suites × 3 seeds)
exactly. At seed 17, [CPU Inductor](compile.json) captured one full graph per
suite, with zero breaks and zero maximum absolute logit difference from eager.
These are static probes at batch eight, depth 4 for A/A+/B and depth 9 for
C/C+. Long-depth accuracy and latency were measured in eager mode.

Hosted CI (`.github/workflows/latent-core.yml`) runs both layers: the three
`pytest` modes audit the committed five-arm matrix (`results.csv`,
`null_check.csv`, `compile.json`) plus the live D+ training/Inductor check,
and a dedicated step executes `studies.latent_core.verify` live at HEAD to
retrain all three hybrid seeds twice, assert all 5,760 OOD A/A+/B/C/C+
answers against `results.csv`, and compile all five suites through CPU
Inductor. Regenerating the full five-arm timing and null matrix
(`studies.latent_core.study`) remains a separate local command below.

From the repository root, use Python 3.12, PyTorch (measured on 2.15.0),
NumPy, pytest and a C++ compiler. The commands save metrics only.

```bash
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0 TORCHINDUCTOR_COMPILE_THREADS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
run_hone_pilot() {
  python3 -I -B -c 'import runpy, sys
sys.path.insert(0, ".")
runpy.run_module("studies.latent_core." + sys.argv[1], run_name="__main__")' "$1"
}
out=$(mktemp -d)
run_hone_pilot study > "$out/results.csv"
run_hone_pilot verify > "$out/compile.json"
run_hone_pilot null_check > "$out/null_check.csv"
python3 -I -B studies/latent_core/report.py "$out/results.csv" --per-seed
python3 -I -B -m pytest -q
python3 -I -O -B -m pytest -q
python3 -I -B -W error -m pytest -q
```

Local wall times were 69.68 s for the matrix and sweep, 35.57 s for replay
and compilation, 10.09 s for the null diagnostic and 10.75 s for the three
test processes. Peak sampled process-tree RSS was 977,020 KiB.
