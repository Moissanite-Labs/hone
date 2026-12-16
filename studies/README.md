# Hone-X v3 at two fixed byte budgets

These measurements used HX03 and the original 56-byte decoder. The [persistent state study](persistence.md) tests what happens when distractors cover both tables, and measures the 24-byte decoder separately.

The previous readout put the space character in the same scale group as several bytes that never appeared in training. On three of six checkpoints the encoder erased the entire row. [Changing just the grouping](diagnosis/README.md) recovered most of the head loss. We then trained a different allocation of the same storage, using four-level feed-forward weights throughout training and keeping the vocabulary projection on its INT8 training grid.

## Held-out bits per byte

Each cell is the arithmetic mean of seeds 17, 61 and 103. Lower is better. The last two rows repeat the code comparison without the two generated encoding tables.

| Packed bytes | Targets | Hone-X v3 | RoPE INT8 | RoPE INT2 | RoPE INT2 + GPTQ |
|---:|---|---:|---:|---:|---:|
| 139,456 | Shakespeare | **2.654724** | 2.827409 | 2.905068 | 2.806853 |
| 414,352 | Shakespeare | **2.549676** | 2.717897 | 2.789696 | 2.749972 |
| 139,456 | Code | **2.185597** | 2.418568 | 2.513841 | 2.404464 |
| 414,352 | Code | **1.970345** | 2.224038 | 2.315091 | 2.251846 |
| 139,456 | Six files | **2.751145** | 2.940973 | 2.982731 | 2.891910 |
| 414,352 | Six files | **2.532015** | 2.755783 | 2.841773 | 2.796289 |

V3 scored lower on each of the 36 paired comparisons across the two full test sets. The narrowest difference was 0.134641 BPB on Shakespeare against the small calibrated INT2 model at seed 61. It also scored lower on each seed and budget in the six-file subset.

We paired every fit by the SHA-256 of its training offsets. Each saw 716,800 byte targets in 1,400 updates of four 128-byte windows. We used AdamW with betas (0.9, 0.95), weight decay 0.01, gradient norm cap 1, a 6% warm-up to 0.003 and cosine decay to 10%. We scored the last weights after packing and reloading. Each evaluation uses an empty state at the beginning of each 128-byte window. The Shakespeare test contains 60,288 predictions. Code has 134 training files, 12 validation files and eight test files separated by path and digest. Predictions never cross file boundaries. Two generated files account for 48,000 of 94,208 code targets.

[Hone-X scores](results/lm.jsonl) · [RoPE scores](controls/results.jsonl) · [Exact byte counts and digests](results/exact.jsonl) · [Six-file sensitivity check](results/subset.jsonl)

### What we matched

The [small and large v3 layouts](../docs/honex.md) use channels and expansion widths of (120, 460) and (192, 1444). Including the header, embeddings, gates, ternary edges, biases and INT8 readout, the files use 3.573 and 2.621 bits per parameter respectively. Two bits describes the hidden projections. All models at a budget consume identical input windows. Width, parameter count, MACs and quantisation procedure differ. Hone-X uses quantisation-aware training. The [RoPE controls](controls/README.md) use post-training quantisation with FP32 activations. The two INT2 columns use the same trained weights, first with a direct group fit and then with training-only ridge calibration and error feedback. These comparisons describe the tested recipes. They leave open how much RoPE could gain from training on its deployment grid.

The conventional RoPE files initially exceeded the v3 files by 80 to 396 bytes. To compare identical byte counts, [the packer](iso.py) omits sign bits known to be zero from a fixed number of scale fields, then positive RMS gains where needed. The format fixes the positions. It rejects negative values and checks that expanding the compact bytes recovers the entire scored file bit for bit. No rows, scale values or logits change. The byte counts exclude runtime buffers and executable code.

These are three paired runs on two small data splits. The readout ablations were exploratory. The v3 runs use the same study data, so further work needs independent corpora and training at scale.

## What the models remember

We trained each [recall network](recall.py) from scratch for 256 updates of eight length-32 examples, supervising queries with four possible values. We used the full model shape at each budget and scored its first four logits. The INT2 control uses GPTQ. Inputs `k + 5v` write value v at key k and `4 + 5k` queries k, with k and v in 0 through 3. The encoding deliberately aligns writes with the first bank. Both networks receive identical raw bytes. A delay trial writes the queried key once in the first four positions, then repeatedly reads and rewrites other addresses without overwriting that key. The test score counts the last query only.

| Bytes | Model | Length 32 /768 | Length 1024 /192 | Length 4096 /48 |
|---:|---|---:|---:|---:|
| 139,456 | Hone-X v3 | 768 | 192 | 48 |
| 139,456 | RoPE INT8 | 756 | 45 | 9 |
| 139,456 | RoPE INT2 | 748 | 60 | 12 |
| 414,352 | Hone-X v3 | 768 | 192 | 48 |
| 414,352 | RoPE INT8 | 767 | 54 | 17 |
| 414,352 | RoPE INT2 | 728 | 55 | 15 |

For [Dyck-2](dyck.c) we reused the packed recall checkpoints. An explicit depth counter directs a push to one of four keys in one of four independent states. A close queries that key **before** comparing the two type logits with the observed bracket. A mismatch sets a sticky rejection flag. All streams share weights. They carry 224 bytes of bank state plus the depth counter and flag. Each length-1024 word contains a nested chain with random immediate leaf pairs in interior gaps. Half have one corrupted chain close. At each of depths 4, 8, 12 and 16, both sizes got 768/768 membership decisions, 768/768 outer closes and 393,216/393,216 close types correct.

These tests depend on the key encoding and, for Dyck, an explicit stack discipline. The language checkpoints were trained separately. Even a ten-byte pair can defeat the raw route. In `[0,0,2,1,3,0,2,1,3,2]`, changing the first 0 to 1 breaks the final match. Each possible first byte has been overwritten before the last close and the models must give identical final logits. [The regression test](../tests/test_memory.py) exercises this failure.

[Per-seed recall](results/recall.jsonl) · [Bounded Dyck-2 counts](results/dyck.jsonl)

## Single-stream CPU decode

Median tokens per second over six [wall-clock trials](results/speed.jsonl), one logical CPU on a shared i9-11900H, GCC 16.2.1 with `-O3 -march=native -ffp-contract=off`. The packed C path uses AVX-512F and VNNI on this machine. We rotate model order, warm up 64 positions and time 4,096 predictions per trial, including a sum over every logit. Input is a deterministic byte sequence. Rates measure the cost of repeated next-byte steps, with no sampling or file I/O.

| C decoder | Length 128 | Length 1024 | Length 4096 | Range at 4096 |
|---|---:|---:|---:|---:|
| Small v3 | 16,371 | 25,948 | 20,387 | 13,827–23,898 |
| Large v3 | 7,823 | 9,760 | 6,724 | 2,876–9,246 |
| Small INT8 RoPE | 32,525 | 8,519 | 3,150 | 1,232–4,486 |

The timing reference uses the small 139,536-byte RoPE runtime layout after restoring sign bits and quantises activations and KV as well as weights. Only this RoPE runtime was timed. The small v3 median at length 4,096 was 6.47 times that reference. Short contexts favoured RoPE. Run-to-run scheduling variation is substantial. Both Hone-X decoders carry 56 bytes across steps. The RoPE reference uses 272 bytes of KV and scales and five bytes of workspace per position.

[Full-sequence CPU PyTorch and incremental C](results/parity.jsonl) agreed on every logit over the first 4,096 test bytes for each language checkpoint. A 10M model completed a CPU training step and safetensors reload. We exercised CPU Inductor and checked 150M tensor shapes on the meta device. The [CUDA smoke tests and H200 launch commands](../docs/training.md) still need a GPU worker.

## Reproduce

Run the following from the project root with Python 3.12, NumPy 2.3.5 and CPU PyTorch 2.8.0 for the recorded setup. The ledger check needs only Python. It checks pairing, digests, budgets and arithmetic on the saved rows. Recomputing the measurements also requires the source bytes.

```bash
python -I -B -W error studies/verify.py
python -m pip install -e '.[test]'
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
make all build/speed build/dyck
python -m pytest -q
```

Follow the [split reconstruction instructions](controls/README.md#reproduce). The full code split includes private source files, so the public manifest alone cannot reconstruct it. For Shakespeare only, use the text preparation command, restrict the task loop and add `--task text` to the control run. Omit the code subset and full-set compaction checks in that case.

```bash
export HONE_DATA=build/data
for task in text code
do
  for scale in small large
  do
    for seed in 17 61 103
    do
      python -m studies.fit --task "$task" --scale "$scale" --seed "$seed"
    done
  done
done
python -m studies.controls.run --out build/controls > build/controls.jsonl
python -m studies.parity build/models/*.hx > build/parity.jsonl
python -m studies.code_subset build/models/code-*.hx build/controls/code-*.bin > build/subset.jsonl
taskset -c 7 build/speed build/models/text-small-17.hx build/models/text-large-17.hx \
  build/controls/text-small8-17.bin > build/speed.jsonl
```

The synthetic inputs are generated locally. Run the exact-size check after both sets of models are available.

```bash
python -m studies.recall --fmt small small8 small2 large large8 large2 > build/recall.jsonl
python -m studies.dyck --models small-17 small-61 small-103 large-17 large-61 large-103 > build/dyck.jsonl
python -m studies.iso > build/exact.jsonl
```
