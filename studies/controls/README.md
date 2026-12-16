# How much RoPE fits in the same space?

A two-bit matrix can buy a wider Transformer, and the scales themselves take space. We trained four two-layer decoders with four attention heads, pre-RMSNorm, GELU and untied byte embeddings, then counted the bytes we actually read back to produce logits.

| Format | Channels | FF width | Parameters | Matrix codes | Scales and gains | Before compaction |
|---|---:|---:|---:|---:|---:|---:|
| small8 | 64 | 258 | 131,904 | 131,584 | 7,952 | 139,536 |
| small2 | 112 | 588 | 421,680 | 105,280 | 34,272 | 139,552 |
| large8 | 112 | 559 | 408,688 | 408,128 | 6,620 | 414,748 |
| large2 | 192 | 920 | 1,100,736 | 274,944 | 139,776 | 414,720 |

The table and `bytes` field give the initial stream sizes in bytes. [The exact-budget check](../iso.py) omits a fixed number of known-zero sign bits from the stored scales and, where needed, positive gains. It rejects any negative field at those positions and verifies byte-for-byte recovery of the scored stream. That yields 139,456 or 414,352 bytes with no change to the logits.

The format name fixes the layout. The headerless stream contains every trained parameter, including embeddings and readout. The INT8 controls store one absolute-maximum scale per row. The smaller INT8 file keeps scales and normalisation gains in FP32. All other files store them in FP16. Activations and the decoded weights used for scoring are FP32, so these are storage budgets. The KV cache, decoded working memory and executable are separate. Scoring with quantised activations can change BPB even for the same file.

For INT2, one FP16 scale multiplies the four levels −3, −1, 1 and 3 in each group of 16 weights. The small model uses groups of 28 inside its two blocks. Each row starts a fresh group. A short final group has its own scale. Given any count of magnitude-three codes, squared error is smallest when those codes go to the largest magnitudes. We try every count, round each fitted scale to FP16 and retain the minimum-error assignment.

We also tested GPTQ on the same two-bit grids. The first 32 sampled training windows supply 4,096 inputs per projection. We accumulate their second moments in FP64, add 0.15 times the mean diagonal to each diagonal entry (floor 1e−12), then propagate column errors using the upper Cholesky factor of the inverse. Each group gets its scale before its first column. Embeddings keep the direct fit. Both versions have identical byte counts.

## Reproduce

From the project root, set `HONE_DATA` to a directory with the raw splits and [splits.json](../splits.json). If you have the original sources, reconstruct the splits by digest

```sh
export HONE_DATA=build/data
python -m studies.prepare --text input.txt --out "$HONE_DATA"
python -m studies.prepare --code-root "$STDLIB" "$SOURCES" --out "$HONE_DATA"
```

The first command needs the unmodified Tiny Shakespeare file (1,115,394 bytes). The second needs 125 CPython 3.12 standard library files and 29 private Python and C source files. Supply the corresponding source directories as `STDLIB` and `SOURCES`. The manifest records every byte count, split and SHA-256 in concatenation order. We verified reconstruction of all six splits. The private files are absent from this repository, so readers without them can reproduce the text runs with `--task text`. No code substitutes are selected when a digest is missing.

For all four formats and both tasks, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    python -m studies.controls.run > controls.jsonl
```

Use `--fmt small2 --task code --seed 17` for one fit. Add `--out build/controls` to keep the packed files. The fixed schedule samples four 128-byte contexts per step for 1,400 steps. Each file resets context. Training windows may overlap and test targets never overlap. [The records](results.jsonl) include hashes of sampled offsets, FP32 parameters and packed bytes. We reused the original small INT8 seed 17 and all small INT2 FP32 checkpoints, with the same optimiser and sampling schedule as the new fits. BPB is total held-out cross-entropy divided by target bytes and ln 2. Hashes can differ across PyTorch builds and CPU kernels.
