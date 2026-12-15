# When does a wider Hadamard block change the better codebook?

A single impulse does not become Gaussian because its transform gets wider: it becomes a row of equal magnitudes. The interesting case is a block containing several impulses and background noise. Their signed sums can change which eight-dimensional codebook makes the smaller error, even though the transform itself preserves energy. Here the ordering changes between 64 and 256 coordinates. Whether that buys anything in a decoder is a separate experiment.

The serving format stores one 12- or 16-bit word per eight weights, one FP32 scale per row, and a shared 128- or 2,048-byte centroid table per rate. Seven sign bits determine an eighth by parity; a further bit selects the quarter shift. The representative masks follow [the finite shifted codebook](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py); the word order here is different. The C11 kernel decodes directly into an integer dot product using AVX2 or VNNI. Python supplies the rest of the pinned forward pass, including sparse row gathers. No checkpoint is included.

[`FINDINGS.md`](FINDINGS.md) gives the byte counts, the held-out comparison and the cost of refreshing a routed readout. The fractions in [`rotation.json`](rotation.json) are the measurements; the printed tables round them. The 24 MiB figure is a **capacity limit on packed projections**, not process RSS and not a claim that every cache line survives a token step.

The [continuous-weight comparison](CONTINUOUS-PTQ.md) starts instead from an FP16 checkpoint and separates post-training quantization from training a smaller decoder from scratch.

## Check the measurements

From this directory, the frozen-result verifier needs only Python's standard library. It independently solves the byte-allocation problem, checks the witness for every point on the frontier, checks the decision against the controls, and compares full-logit digests across builds.

```sh
python -I -B verify.py
python -I -O -B verify.py
python -I -B -W error verify.py
```

## Reproduce the forward pass

Use Python 3.12, NumPy, a C11 compiler and an x86 CPU with AVX2. Supply `CHECKPOINT_DIR` (the external deployment package with its manifest and parity fixture) and `REPO` (a checkout whose object database contains `831c08dee7f186323389fd70d6a515c87de7b116`). The input reader checks the package digest before using it. The two upstream source files are checked independently; the checkout need not be on the measured branch.

```sh
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 RAYON_NUM_THREADS=4
OUT=$(mktemp -d)
export RUNTIME_ROOT="$OUT/runtime" TMPDIR="$OUT"
mkdir -p "$RUNTIME_ROOT/csrc"
REV=831c08dee7f186323389fd70d6a515c87de7b116
git -C "$REPO" show "${REV}:hone/export_sram.py" > "$RUNTIME_ROOT/export_sram.py"
git -C "$REPO" show "${REV}:hone/csrc/hone_sram_lut.c" > "$RUNTIME_ROOT/csrc/hone_sram_lut.c"
sh build.sh "$OUT/build"
python -I -B rotation.py > "$OUT/rotation.json"
python -I -B rotation.py --full-width > "$OUT/full_width.json"
python -I -B moments.py > "$OUT/moments.json"
python -I -B allocation.py > "$OUT/allocation.json"
python -I -B readout.py > "$OUT/readout.json"
```

`validation.py` reads public Parquet ranges and rebuilds the train-only vocabulary. It writes the token stream only if its *entire* SHA-256 matches the published split. Use `pyarrow`, `huggingface_hub`, `fsspec` and `tokenizers==0.22.1` for this step. A previously authenticated stream works offline.

```sh
python -I -B validation.py "$OUT/validation.u16"
python -I -B quality.py "$OUT/allocation.json" "$OUT/build/native.so" \
  --validation "$OUT/validation.u16" > "$OUT/quality.json"
python -I -B footprint.py "$OUT/allocation.json" "$OUT/quality.json" > "$OUT/footprint.json"
python -I -B sensitivity.py "$OUT/allocation.json" "$OUT/build/native.so" \
  "$OUT/validation.u16" > "$OUT/sensitivity.json"
```

To exercise AVX2 without VNNI, substitute `avx2.so` for `native.so` in the quality command. The standalone sanitizer self-test runs during `build.sh`. For the instrumented forward, use a separate upstream compiler cache so an uninstrumented ternary library cannot satisfy the loader:

```sh
cache="$OUT/instrumented/hone_c11_cache"
mkdir -p "$cache"
cc -O3 -march=native -std=c11 -fPIC -shared -fsanitize=address,undefined \
  -fno-sanitize-recover=all -fno-omit-frame-pointer "$RUNTIME_ROOT/csrc/hone_sram_lut.c" \
  -lm -o "$cache/libhone_sram_d30ba294576d2a90.so"
TMPDIR="$OUT/instrumented" LD_PRELOAD="$(cc -print-file-name=libasan.so):$(cc -print-file-name=libubsan.so)" \
  ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  python -I -B quality.py "$OUT/allocation.json" "$OUT/build/san.so" \
  --validation "$OUT/validation.u16" > "$OUT/sanitized.json"
```

There is no job launcher, upload step or training step.
