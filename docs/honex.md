# Hone-X v3

What made a space so expensive? A single E8-15 scale covered over eight vocabulary rows, and the rows giving the model its most frequent predictions had much smaller norms than many rows for bytes it had never seen. Changing only the space row of the first Shakespeare checkpoint added 0.831 bits per byte. The [six-checkpoint diagnosis](../studies/diagnosis/README.md) isolates the effect by changing the order of rows, the direction of the weight error and the calibration of the head.

V3 gives the hidden maps four levels throughout training. This leaves room for an INT8 readout on the very same grid used to compute the training loss. The [paired study](../studies/README.md) measures the whole file. The [training guide](training.md) covers single-device PyTorch, CUDA, restart, generation and safetensors export.

## From a byte to a state

In the original HX03 route the first two stages each receive the seven most recent bytes and a table of the most recent byte written at each address. Byte `x` writes to `x % 5` in the first table and `(x ^ (x >> 4)) % 9` in the second. Nine letters, `ABCDEFGIL`, overwrite every slot.

HX04 uses the five first-table gates for the first five bytes in arrival order. Once written, each stays fixed until reset. The second bank receives the six most recent bytes, the running sum of all bytes modulo 256 and the same nine-address table. Both routes include the current write. For bank index `b` starting at zero, a stored byte selects gate `(x >> (2 - b)) % 5` if bit 5 is set and gate 5 otherwise. Each slot has its own six vectors. Empty slots contribute zero.

To compose two HX04 segments, concatenate their prefixes and take the first five bytes, concatenate their recent windows in time order and take the last seven, keep the rightmost nonempty write at each address and add their sums modulo 256. Each component is associative, with the empty segment as identity. A common suffix translates both sums by the same amount. It preserves every existing sum difference, including any single substitution anywhere in equal-length streams. It also preserves any difference at an already filled prefix position. This rules out a universal reset. It still allows collisions, for instance `startAB` and `startBA` followed by `ABCDEFGIL`. The [paired experiment](../studies/persistence.md) measures how much the trained network can recover.

[Parallel training](../honex/routing.py) uses causal prefix indices, a cumulative sum and a cumulative maximum of write timestamps. An embedding bag sums precomputed embedding times gate vectors. The table has one extra row per slot to represent empty. The computation has no Python loop over sequence positions. Additional stages operate on the same token's residual, so depth adds no carried state.

## Refinement and rounding

Write `R(x)` for `floor(x + 0.5)`, saturated to [−127, 127]. Multiply embeddings and biases by 32 and gates and readout by 128 before applying R. The first two stages sum the live products in each bank and apply `R(z + sum / 128)`, starting at zero. The feed-forward maps use

```text
u = max(0, R(up @ z / 128))
b = R(z + down @ u / 128) + bias
x = R(b[0])
y = R(b[1] + A @ x / 64)
z = concat(x, y, R(b[2] + (B @ x + C @ y) / 64))
```

The three blocks have equal width. A, B and C round at scale 8 and clip at ±1. In a simultaneous refinement the first block settles in one round, the second in two and the third in three, even at saturation. The dependency order above uses each edge once. The logits are `out @ z / 4096`.

The up and down projections map each FP32 master weight directly onto `g × {−3, −1, 1, 3}` in integer units. Thresholds in units of 128 times the master are −2g, 0 and 2g, with ties towards the larger level. The straight-through derivative with respect to a master is 128. For R the derivative is one inside the clamp and zero outside. We chose integer gains proportional to inverse square root fan-in and reduced the down gain with depth. For channels d, expansion f and depth n the respective gains are the nearest integers to `4 sqrt(120/d)` and `3 sqrt(920/(f n))`, ties to even, with a minimum of one. They are global to the model and require no learned scale tensors. The two study settings use (4, 3) and (3, 2).

## Packed C11 decoding

```bash
make
python -m honex.packed runs/cpu build/model.hx
printf 'To be' | build/decode build/model.hx > build/logits.f32
```

The executable emits 256 native float32 logits for each input byte. For an embedded decoder, call [hx_init](../csrc/honex.h) once with an immutable buffer and keep the buffer alive. It validates dimensions, exact size, gains, signed bytes and ternary codes. Allocate `hx_scratch(&model)` bytes per concurrent call and initialise one `hx_state` per stream with `hx_reset`. Each `hx_step` takes one byte. Reset at document boundaries. Loading and stepping leave all weights in packed form.

`make` targets the build machine. AVX-512F selects a vectorised 2-bit dot product and VNNI enables unsigned-code × signed-byte dot products. They subtract the signed input sum with the corresponding zero point. Use `make -B NATIVE=` for portable C11. The decoder needs d + f bytes of caller scratch plus a fixed 16 KiB mixer buffer on the stack, output and ordinary function locals. The [PyTorch stream](training.md#decode-one-byte-at-a-time) has its own expanded shared buffers.

Both C routes now carry exactly [24 bytes](../csrc/state.h). Recompile C callers and reset existing streams because the previous state occupied 56 bytes. HX03 weights still reproduce the original logits. The all-zero state is empty, including when a document begins with NUL.

| Byte offsets | HX04 | HX03 |
|---|---|---|
| 0–6 | Recent, newest first | Same |
| 7–15 | Nine last writes | Same |
| 16–20 | First five bytes, oldest first | Five last writes |
| 21–22 | Little-endian occupancy mask for offsets 0–15. Bits 0–4 also mark the first five bytes | Occupancy mask for offsets 0–15 |
| 23 | Running sum modulo 256 | Five occupancy bits for offsets 16–20 |

The 16-byte header begins with ASCII `HX03` or `HX04` and six little-endian unsigned 16-bit fields for d, f, n, up gain, down gain and zero. The tag selects the route the model trained on. The payload is row-major. Signed bytes use two's complement. Every two-bit array packs four adjacent entries per byte, first entry in the low bits.

| Order | Data | Bytes |
|---|---|---:|
| Once | Embeddings and gates, INT8 | 424d |
| Per stage | Bias, INT8 | d |
| Per stage | A, B, C as codes 0, 1, 2 for −1, 0, 1 | d²/12 |
| Per stage | Up then down as codes 0 through 3 | df/2 |
| Once | Output, INT8 | 256d |

The C accumulators are signed 32-bit. In the two study models each integer dot fits exactly in float32. For wider readouts the worst-case bound d × 127² can exceed 2²⁴. Compare large-scale exports numerically and validate quality after training with autocast. The storage budget covers the weights and header. Neither process memory nor training memory follows from that number.
