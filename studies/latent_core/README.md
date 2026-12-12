# When does a protected slot beat a discrete scratchpad?

**The joint accuracy gate failed.** On the same register queries with 64 conflicting
writes, the slot model scored 100% and chain-of-thought (CoT) scored 16.93% at
held-out depths. On graph walks both were strong. The slot model's 3.73-point
lead fell short of the required ten. On the stack, CoT pulled ahead at **depth 9**
in every seed.

This small synthetic CPU pilot explores H1 and H4. The [protocol](PROTOCOL.md)
fixes the comparisons before held-out evaluation. The [counts](results.csv)
include every seed, condition, arm, paired disagreement and cost.

## Gate 1 · Depth and conflicting writes

Each row pools 1,152 predictions per arm over depths 16, 32 and 64 and seeds
17, 29 and 43. Gains are percentage points. Time ratios use the median of
the nine cell latencies per arm. The word ratio is 32× in each row.

| Condition | Slots over CoT | Slots over GRU | CoT time / slots | Gate |
| --- | ---: | ---: | ---: | --- |
| A, clean registers | +0.95 | +75.52 | 6.19× | Miss |
| A+, conflicting writes | +83.07 | +74.74 | 6.38× | Pass |
| B, graph walk | +3.73 | +73.52 | 3.88× | Miss |

At B depth 64 alone, slots gained 11.20 points. CoT got 128, 87 and 126 of
128 right across the three seeds. One run accounts for 41 of the 43 errors.
This variability and the perfect ties at 16 and 32 limit the evidence for a
general advantage on clean inputs.

### Final word accuracy (%)

ID averages depths 2, 4, 6 and 8. For A+ these are familiar depths with a
novel attack. Each single depth has 384 draws. The final two columns show
the retrained shuffled controls on true labels. Chance is 25%.

| Suite | Arm | ID | 16 | 32 | 64 | Null ID | Null OOD |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | CoT | 100 | 100 | 100 | 97.14 | 26.76 | 25.00 |
| A | Direct | 23.96 | 26.82 | 21.09 | 28.39 | 24.28 | 26.65 |
| A | GRU | 25.39 | 23.70 | 24.22 | 25.52 | 25.33 | 26.74 |
| A | Slots | 100 | 100 | 100 | 100 | 25.46 | 27.00 |
| A+ | CoT | 8.33 | 14.32 | 15.36 | 21.09 | 25.46 | 26.04 |
| A+ | Direct | 23.83 | 27.34 | 20.31 | 28.12 | 23.76 | 26.30 |
| A+ | GRU | 25.59 | 25.26 | 24.74 | 25.78 | 24.93 | 26.56 |
| A+ | Slots | 100 | 100 | 100 | 100 | 25.46 | 27.00 |
| B | CoT | 100 | 100 | 100 | 88.80 | 23.57 | 24.74 |
| B | Direct | 26.76 | 23.18 | 26.56 | 26.04 | 24.54 | 24.05 |
| B | GRU | 28.65 | 26.56 | 24.22 | 28.65 | 24.61 | 24.13 |
| B | Slots | 100 | 100 | 100 | 100 | 24.54 | 24.05 |
| C | CoT | 100 | 100 | 100 | 100 | 33.98 | 24.65 |
| C | Direct | 27.47 | 23.96 | 25.26 | 21.88 | 25.13 | 24.22 |
| C | GRU | 40.04 | 29.17 | 22.14 | 25.00 | 26.04 | 24.48 |
| C | Slots | 100 | 22.92 | 26.30 | 21.88 | 25.46 | 24.13 |

**The shuffled CoT control exceeded chance on short stacks.** Shuffling
whole traces preserves within-trace correlations. A model returning the
start word scores 25% + 75% × 2⁻ᵈ in expectation because all masks can be
off. In a [post hoc replay](null_check.csv), the shuffled model returned the
start on 63.15% of ID inputs. Constantly copying the start would score
32.81% here. Independently permuting held-out targets gave 399/1,536
(25.98%) on ID and 283/1,152 (24.57%) on OOD. This is consistent with a
shortcut. It leaves the original 33.98% control result in place.

## Gate 2 · Exact stack obstruction and measured crossover

C pushes independent two-bit words, then presents a uniform start word and
one independent fair mask per pop. Each nested operation XORs the accumulator
with the last pending word if its mask is on. For any two different prefixes,
a suffix selecting one differing word separates their answers. An exact
one-pass solver therefore needs at least 4ᵈ distinct post-push states.

The slot implementation retains only the first eight words. The accumulator
starts afresh from the supplied start. There is no prefix reread. At depth
nine, two prefixes differing only in the ninth word have identical banks
and can require different answers. With r = max(0, d − 8) dropped words,
the probability all their masks are off is 2⁻ʳ. Otherwise at least one
independent uniform word is missing, so conditional accuracy is 25% at
best. The optimal expected accuracy for this store is 25% + 75% × 2⁻ʳ.
Sampling can put an observed rate above that expectation.

| Depth | CoT % | Slots % | Optimal expectation % | Only CoT correct | Only slots correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 through 8, each | 100 | 100 | 100 | 0 | 0 |
| 9 | 100 | 62.76 | 62.50 | 143 | 0 |
| 10 | 100 | 43.75 | 43.75 | 216 | 0 |
| 11 | 100 | 33.33 | 34.38 | 256 | 0 |
| 12 | 100 | 32.03 | 29.69 | 261 | 0 |
| 16 | 100 | 22.92 | 25.29 | 296 | 0 |
| 32 | 100 | 26.30 | 25.00 | 283 | 0 |
| 64 | 100 | 21.88 | 25.00 | 300 | 0 |

The architectural collision and the empirical crossing coincide at **D* = 9**.
The paired advantages at nine were 49, 45 and 49 examples, with no reversals.
The proof depends on the single-word write policy and the absence of any other
persistent channel. A recurrent model that compresses its prefix differently
falls outside the proof. CoT has a tape that grows with depth and a positional
prior for reading it. Its measured range ends at 64.

## What is being compared?

[Tasks](tasks.py) share an ordered record prefix, a start word and d instructions.
Every operation is bijective in the current word, so a uniform start balances
all four answers. A binds eight randomly ordered registers. It queries the
first one exactly once and accumulates XORs from the rest. A+ appends 64
copies of the first key with its complemented value before the query.
B draws two noncommuting permutations on four vertices as colored edges.
Each step follows the requested color from the current vertex. Depth is
held out, while the graph family and word alphabet stay fixed. Fresh draws
can repeat short examples.

* Both [Transformers](transformer.py) have two pre-norm causal blocks, width
  40, two heads, 96-wide feed-forwards and sinusoidal positions. Direct reads
  the whole program with a start word and blanks. CoT learns shifted traces
  by teacher forcing and rolls out greedily with a KV cache. On C it also
  predicts one discrete copy per push in a parallel causal pass, discards
  that cache and reads its emitted tape. Both get a +10 attention bias
  between corresponding push and pop positions. No operand values enter
  the bias.
* The 80-wide [GRU](latent.py) consumes the stream once. The slot model
  binds records by exact key equality. The earliest matching index for a
  resident key cannot change when records are appended. Empty addresses
  read as zero. A and C use key matches, B uses a soft dot-product read
  over slots of the requested color. A tied MLP updates a 32-dimensional
  continuous state from that read, the state, their product and a control
  embedding. Both latent models project to words only once, at the end.
* [Training](train.py) uses one multitask model per arm and seed, 360
  AdamW steps at 0.004, batch 32 and gradient clipping at 1. Latent models
  use final cross-entropy and trace MSE on 32 sign-code coordinates. CoT
  uses token cross-entropy and the extra copy loss on C. Direct receives
  only the final label. The null shuffles traces and copy targets together
  within task and depth, with identical examples and initialization.

These priors matter. Multiplication of the sign codes represents XOR exactly,
and B's node codes and color filter supply routing structure. The learned
transition still has to use those features. The experiment compares whole
systems under a parameter budget. It cannot isolate the effect of slots alone
or establish an advantage for general language reasoning.

### Cost per graph example at depth 64

| Arm | Trainable parameters | Reference FLOPs | Emitted words | Median µs |
| --- | ---: | ---: | ---: | ---: |
| CoT | 30,516 | 5,096,608 | 64 | 11,199.246 |
| Direct | 30,516 | 5,918,139 | 1 | 442.461 |
| GRU | 30,764 | 4,270,000 | 1 | 1,038.021 |
| Slots | 29,884 | 3,838,144 | 1 | 3,351.370 |

Parameter spread is 2.94% relative to the smallest arm. [Accounting](cost.py)
uses the exact dense tensor shapes including prefill, cached decoding and C
copies. Count one per scalar addition, multiplication, division or nonlinear
function, 2k−1 per length-k dot and 2k for a biased dot. Count normalization
and softmax explicitly. Comparisons, memory operations, indices and integer
routing are excluded. Hardware fusion can change the executed instruction
count. The fixed bank bounds persistent information. The batched implementation
also materializes key matches, reads and a trajectory, which grow with input.

[Timing](study.py) includes input encoding, reasoning and greedy output from
an existing batch of one, excluding data generation and training. Each cell
uses one warm-up and the median of five eager runs on one i9-11900H CPU
thread. The table uses the median over seeds. The CSV gives nanoseconds and
costs for all conditions. Latencies depend on the host and system load.

## Gate 3 · Replay and compilation

Seed 17 reproduced all slot parameters, buffers and checked outputs exactly.
[CPU Inductor](compile.json) captured one full graph with zero breaks per
sampled shape (batch eight, A+ and B at four steps, C at nine). Maximum
absolute logit error was 2.38 × 10⁻⁷ against eager execution. This covers
three static shapes. The study timed eager execution throughout.

### Reproduce from the repository root

Use Python 3.12 with PyTorch (measured on 2.15.0), NumPy, pytest and a C++ compiler
for Inductor. The commands write only metrics to the temporary directory.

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
python3 -I -B studies/latent_core/report.py "$out/results.csv"
python3 -I -B -m pytest -q
python3 -I -O -B -m pytest -q
python3 -I -B -W error -m pytest -q
```

The tests exercise the models and audit the checked-in measurements.
The separate verification command retrains and invokes Inductor. Local
wall times were 50.13 s for the study, 28.88 s for verification, 8.71 s
for the follow-up null check and 13.82 s across the three pytest processes.
Sampled peak process-tree RSS was 1,056,848 KiB during compilation.
