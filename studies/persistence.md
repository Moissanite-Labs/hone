# How long can a byte survive?

The old [delayed reads](README.md#what-the-models-remember) left one address untouched for 4,096 bytes. Nine ordinary letters suffice to remove that exemption.

```text
byte                       A B C D E F G I L
x mod 5                    0 1 2 3 4 0 1 3 1
(x xor (x >> 4)) mod 9     6 7 8 1 2 3 4 5 0
```

After the L, every last write in stationary HX03 comes from this word. So do both seven-byte windows. Each gate depends only on its slot and byte, and the residual starts at zero every step. Every prefix therefore gives identical next logits for any weights. A shorter word must miss at least one of the nine addresses, which can still contain different bytes. Four equiprobable answers then give at most 25% accuracy **after the reset**.

An earlier scan of 12 Markdown files found that 121,160 of 122,231 overlapping 128-byte windows covered all 14 addresses (99.12%). Each hit rules out any influence from before that window. A miss leaves the question open. The percentage describes that sample. The [nine-byte regression](../tests/test_memory.py) needs no corpus.

[HX04](../docs/honex.md#from-a-byte-to-a-state) keeps the first five bytes and a sum modulo 256 in the same 24 bytes that suffice to repack HX03. The tests split chunks before the fifth write, check every length from 1 through 64 of a repeated reset attack and exhaust all 65,536 sum/byte transitions. The prefix guarantee holds for any suffix length. A later transposition can still disappear. Storing the header also means a caller must reset between documents.

## Can the model read the retained bytes?

Each [message](persistent.py) starts with five shuffled records, one per key. A fresh random permutation of the alphabet per seed assigns single bytes to the 20 key/value pairs and five queries. The last byte asks for one of four values. Each group of four messages shares all bytes except the requested record. Distractors sample the entire alphabet. We also replace the end of that noise with the reset, a permutation of it, or 64 forged records and queries. We score the final query under each attack and count a robust success only if all four predictions are right.

All arms have 21,360 parameters and see the same 800 batches of 64 messages. A quarter of batches have no noise, the rest have total lengths 24–96. HX03, HX04 and the 24-byte rolling window train the same two 24-channel stages with width 48 on the first four logits. The window reads its four newest bytes twice to fill 28 gates. The EMA gets six FP32 averages of learned byte embeddings with half-lives 1, 4, 16, 64, 512 and 4,096. A query embedding and a four-output MLP use the remaining budget. This matches parameter counts, including unused output rows in the byte models. EMA uses more weight bytes. We evaluate its recurrence by summing the geometric series, so FP32 addition order can differ from sequential updates.

### Correct answers out of 3,000 per row

| Length | Final distractors | HX03 | Window | EMA | HX04 | HX04 shuffled labels |
|---:|---|---:|---:|---:|---:|---:|
| 6 | None | 2,964 | 2,967 | 2,060 | 2,999 | 803 |
| 128 | Random | 750 | 750 | 933 | 3,000 | 749 |
| 128 | ABCDEFGIL | 750 | 750 | 912 | 2,996 | 751 |
| 128 | Permuted | 750 | 750 | 926 | 2,998 | 749 |
| 128 | Forged | 750 | 750 | 842 | 2,994 | 747 |
| 4,096 | Random | 750 | 750 | 750 | 2,995 | 776 |
| 4,096 | ABCDEFGIL | 750 | 750 | 750 | 2,996 | 775 |
| 4,096 | Permuted | 750 | 750 | 749 | 2,999 | 777 |
| 4,096 | Forged | 750 | 750 | 750 | 2,991 | 773 |

[Seeds 17, 61 and 103](results/persistent.jsonl) each contribute 1,000 queries per length. At 4,096 bytes HX04 got 11,981/12,000 (99.84%), 74.84 percentage points above the best control. Shuffling targets on the same predictions gave 3,101/12,000 (25.84%). All four attacks used the same underlying queries. HX04 answered 2,987/3,000 correctly on every variant at 4,096 and 2,989/3,000 at 128. The lowest robust seed score was 98.9% and the smallest per-attack lead across seeds and delays was 67.3 points. The gates were 90% and 10 points respectively.

This is header recall. A five-byte copy and a known codebook would solve this specific format exactly. The task says little about replacing a fact halfway through a document. On [Tiny Shakespeare](results/persistent-text.jsonl), pairing the same small models on 1,400 identical batches of four windows and 60,288 held-out targets raised mean loss from 3.13997 to 3.14513 bits per byte. Each seed cost between 0.00351 and 0.00813 bits per byte.

## What does one step cost?

[CPU timing](state_speed.c) on one i9-11900H logical CPU, GCC 16.2.1, native optimisation. After six warm-ups we alternated the order for 101 pairs with identical random bytes. The table gives percentiles of process CPU time per byte across blocks. Each block contains 64 streams of 4,096 bytes for routing or one stream for full decoding. The latter uses identical synthetic packed weights at width 48 and depth two.

| Nanoseconds per byte | HX03 median | HX04 median | Change | HX03 p95 | HX04 p95 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Original 56-byte update vs HX04 | 6.0026 | 4.3633 | −27.31% | 6.2356 | 4.4988 | −27.85% |
| Full C decoder, 24 bytes each | 3,228.4331 | 3,202.5205 | −0.80% | 3,290.6462 | 3,298.2822 | +0.23% |

Both p95 changes clear the 15% limit. The [CPU Inductor tests](../tests/test_inductor.py) on PyTorch 2.15.0 found one graph and zero breaks for each training loss and frozen step. Static and dynamic FP32 and BF16 logits matched exactly. The largest absolute gradient difference across the eleven parameter tensors was 1.12 × 10⁻⁸.

## Does either controller earn its place?

Both [scalar experiments](stability.py) failed their gates. Neither changes the model.

### Third differences

At each depth the proposal is `p = h[t−1] + r(1−h[t−1]) + drive[t]`. For order n we solve `h[t] + g Δⁿh[t] / 2ⁿ = p` for the new state, with `Δ³h[t] = h[t] − 3h[t−1] + 3h[t−2] − h[t−3]`. A pure alternation multiplies the nth difference by 2ⁿ, so matching g removes a trivial gain advantage. The EMA brake uses 0.75g times the gap from the preceding half-weight moving average.

We paired 64 trajectories at rates 0.20–0.45 with and without an alternating drive plus a nearby random-phase tone. Energy is the mean squared difference from the clean run over the final 64 of 256 iterations. Suppression is the ratio of raw to damped alternating amplitude. Clean settling counts steps to enter and remain within 1% of the target.

| Gain 2 | Energy | Reduction | Suppression | Clean steps | Clean absolute error at 16 |
|---|---:|---:|---:|---:|---:|
| Undamped | 0.01246333 | 0% | 1× | 12.5625 | 0.004519 |
| Δ¹ | 0.00257296 | 79.36% | 2.20068× | 27.3594 | 0.067363 |
| Δ² | 0.00263695 | 78.84% | 2.20068× | 10.0781 | 0.001681 |
| Δ³ | 0.00275239 | 77.92% | 2.20068× | 12.8906 | 0.004975 |
| EMA | 0.00254308 | 79.60% | 2.20068× | 59.3750 | 0.266608 |

Δ³ needed lower energy than every control without sacrificing suppression, clean error or settling. It took 2.61% longer than the undamped recurrence to settle. Δ² left less oscillation energy at all three gains (1, 2 and 4) and settled sooner at gain 2.

### Two timescales after a shift

The fast estimator adds a fraction of the latest prediction error. Every four observations the slow loop checks the absolute mean signed error, switching gain above 1.5σ and returning to 1/16 below 0.75σ. The single-loop adaptive control adjusts on each error. Huber SGD clips errors at 3σ. Plain squared-error SGD gives the EMA update.

Each method tried the same six gains on 48 calibration streams. We chose the fastest with no-shift RMSE ≤0.30σ. In 256 fresh paired trials the mean jumped by ±6–12σ at a random index from 32 to 47, or stayed at zero with identical noise. Recovery begins at the first of four consecutive estimates within 10% of the jump. A miss costs 65 steps. There were none.

| Estimator | Selected gain | Mean recovery steps | No-shift RMSE in σ |
|---|---:|---:|---:|
| Adaptive | 1 | 4.058594 | 0.254973 |
| Huber SGD | 0.125 | 26.746094 | 0.268234 |
| EMA | 0.125 | 18.488281 | 0.268626 |
| Ashby | 0.75 | 6.640625 | 0.204675 |

The slow loop reduced noise on the unshifted streams. It took 1.63619× the adaptive control's recovery time, missing the ≤0.5× gate.

## Reproduce

From the repository root with the [test dependencies](README.md#reproduce) installed, run

```bash
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
make all build/state_speed
python -m studies.persistent
python -I -B studies/stability.py
build/state_speed
python -I -B -m pytest -q
```

Only the optional text comparison needs the [hashed Shakespeare split](controls/README.md#reproduce). With that directory in `HONE_DATA`, run `python -m studies.persistent --text`. The synthetic readers and text models train in memory. No checkpoint download is required. `studies.persistent` prints its final `{"recall_gate": ...}` JSON receipt in all cases and exits with a nonzero status when `recall_gate` is `OBSTRUCTION`.

Hosted CI (`.github/workflows/honex.yml`) runs two distinct checks rather than the full 3-seed, 800-step, 4,096-byte reproduction above: `studies/verify.py` performs a fail-closed recomputation of all committed per-seed counts, paired robust-success union bounds, recall thresholds, and paired text deltas in `studies/results/persistent.jsonl` and `studies/results/persistent-text.jsonl`, and a bounded live replay (`python -B -m studies.persistent --seeds 17 --steps 500 --groups 16 --lengths 6 128`) verifies end-to-end training, packed-checkpoint parity, and the recall gate exit code at HEAD.
