# Register-Resident C11 AVX-512 `600-Cell+8` (`2.0000 bpw`, `1 KiB` LUT) Kernel

Packing four weights into one byte (`2.0000 bpw`) usually forces an unattractive trade between independent `2`-bit scalar levels (`{-1.51, -0.45, +0.45, +1.51}`) that waste spherical volume in $\mathbb{R}^4$ and multi-kilobyte vector codebooks that spill out of registers into L1D port contention. On $S^3 \subset \mathbb{R}^4$, the `120` vertices of the regular `600-cell` ($2I \subset \mathrm{SU}(2)$) saturate the Coxeter–Few–Rogers simplex covering bound with worst-case squared cosine $\frac{7 + 3\sqrt{5}}{16} \approx 0.8568$, and adding `8` antipodal deep-hole vertices from the dual `120-cell` fills a `7`-bit directional budget (`128` unit directions) so the remaining bit in each byte selects a two-level $\chi_4$ radial gain (`{1.356056, 2.430043}`). Because `256` states in $\mathbb{R}^4$ occupy `256 × 4 B = 1,024 B` (`1.000 KiB`) when quantised to signed `int8` (or `+128`-biased `uint8`), the entire codebook fits inside `16` AVX-512 `ZMM` registers (`4` coordinate planes × `4` registers per plane), decoding through in-register `vpermt2b` byte permutations into `vpdpbusd` VNNI dot products without touching L1 data cache for table lookups.

## Codebook Geometry and Register Execution

Each packed byte `b = (g << 7) | dir7` indexes one `4D` vector $c_b \in \mathbb{R}^4$:

1. **Directional shell (`dir7` $\in \{0,\dots,127\}$):** `8` signed coordinate axes ($\pm e_i$), `16` half-integer vertices ($\frac{1}{2}(\pm 1, \pm 1, \pm 1, \pm 1)$), `96` even permutations of $\frac{1}{2}(\pm \varphi, \pm 1, \pm \varphi^{-1}, 0)$ with $\varphi = \frac{1+\sqrt{5}}{2}$, and `8` antipodal deep holes proportional to $\pm(7+3\sqrt{5}, \pm(1+\sqrt{5}), \pm(1+\sqrt{5}), \pm(1+\sqrt{5}))$ with an even number of minus signs on the last three coordinates.
2. **Radial $\chi_4$ shell (`g` $\in \{0, 1\}$):** Two radial levels $\{1.356056, 2.430043\}$ scaled by `Q_SCALE = 52.0` and rounded to signed `int8` (`[-126, +126]`), with canonical `1,024 B` LUT SHA-256 `88020fd70bde699f4813711d554133be5915ee1b9d819bdfa499980e4211e04d`. Tables initialize once through `pthread_once`, and both `shc_get_lut_i8()` and `shc_get_codebook_f32()` observe that same initialization guarantee.
3. **In-register AVX-512 VBMI + VNNI inner loop (`sixhundred_cell_c11.c`):** A `64`-byte load of packed indices (`256` weights across `64` `4D` blocks) reconstructs all four `+128`-biased `uint8` coordinate planes through two `_mm512_permutex2var_epi8` (`vpermt2b`) instructions and one `bit-7` mask blend per plane, and accumulates four rows simultaneously with `_mm512_dpbusd_epi32` (`vpdpbusd`), subtracting $128 \sum_j x_{q,j}$ once per row at epilogue so the C11 scalar fallback and the AVX-512 VBMI+VNNI path agree to `0` ULP.
4. **Defensive packed-ternary boundary checks:** Packed `5`-trit ternary APIs (`shc_dequantize_ternary_5trit`, `shc_gemv_ternary_5trit_f32`, and `shc_bench_layer_suite_us`) validate that every packed byte is `< 243` before executing, and the tiled ternary lookup rows allocate `256` slots with `243..255` zeroed as defense-in-depth so no row path can read out of bounds.

## Multi-Seed Distortion Verification (`5` Seeds, `1,024` / `2,496` / `896` Gaussian Projections)

Across five independent seeds (`42`, `137`, `2026`, `202612`, `99991`), `600-cell+8` (`2.0000 bpw` payload, `2.03125 bpw` including one `FP32` row scale per `1,024` columns) lowers mean squared error on every seed relative to both `5`-trit packed `Hone-0` ternary (`1.6000 bpw`) and equal-bit scalar `2`-bit Lloyd–Max (`2.0000 bpw`), while trailing `Q2_K` (`84 B / 256w = 2.6250 bpw`), which spends `31.25%` more bits on `16`-weight affine scales and minima:

| Seed | `600-Cell+8` (`2.00 bpw`) MSE | `Hone-0` Ternary (`1.60 bpw`) MSE | Scalar `Q2` (`2.00 bpw`) MSE | `Q2_K` (`2.625 bpw`) MSE | vs Ternary | vs Scalar `Q2` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `42` | `0.105978` | `0.191764` | `0.117540` | `0.076272` | `-44.74%` | `-9.84%` |
| `137` | `0.105897` | `0.191347` | `0.116847` | `0.076172` | `-44.66%` | `-9.37%` |
| `2026` | `0.105842` | `0.191571` | `0.117316` | `0.076340` | `-44.75%` | `-9.78%` |
| `202612` | `0.105645` | `0.191352` | `0.116853` | `0.076207` | `-44.79%` | `-9.59%` |
| `99991` | `0.105789` | `0.191683` | `0.117611` | `0.076392` | `-44.81%` | `-10.05%` |

## Synthetic Scale-2 Projection Sweep Benchmark

The timing arms below are a **synthetic projection sweep** over randomly populated packed weight buffers and a fixed random input vector—**not** end-to-end token inference. They exclude attention softmax, KV cache reads/writes, RoPE, RMSNorm, sampling, and inter-layer data dependencies, and the harness does **not** record hardware LLC or DRAM performance counters. Measurements were collected on an 8-core x86-64 AVX-512 VBMI+VNNI CPU (`24 MiB` nominal L3, `gcc -std=c11 -O3 -march=native -ffp-contract=off -Wall -Wextra -Werror`) using the lock-free leader-rescue worker pool (`results_sixhundred_cell_c11.json`).

### Individual Synthetic Scale-2 Core Projections (Median $\mu\mathrm{s}$, `35` Trials)

Across all three tested core shapes and thread counts (`1T`, `4T`, `8T`), `600-cell+8` outruns both `5`-trit ternary (`6.90x–10.92x`) and `84 B` `Q2_K` (`1.23x–1.71x`). Four-weight bytes avoid `256`-column `Q2_K` super-block padding (on `K = 2,496`, `2,496 % 256 != 0` pads `Q2_K` to `2,560` columns whereas `2,496 % 4 == 0` has zero tail waste) and decode in registers without per-subblock `4`-bit scale/min extraction:

| Projection (`R × C`) | Threads | `600-Cell+8` ($\mu\mathrm{s}$) | `Q2_K` VNNI ($\mu\mathrm{s}$) | `5`-Trit Ternary ($\mu\mathrm{s}$) | vs `Q2_K` | vs `5`-Trit | `600-Cell+8` (`GW/s`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `attn_q_o` (`1024 × 1024`) | `1T` | `24.84` | `40.11` | `245.24` | `1.615x` | `9.871x` | `42.206` |
| `attn_q_o` (`1024 × 1024`) | `4T` | `9.16` | `13.46` | `77.25` | `1.469x` | `8.430x` | `114.436` |
| `attn_q_o` (`1024 × 1024`) | `8T` | `11.11` | `13.67` | `76.59` | `1.231x` | `6.896x` | `94.407` |
| `ffn_down` (`1024 × 2496`) | `1T` | `58.43` | `99.77` | `598.62` | `1.708x` | `10.246x` | `43.747` |
| `ffn_down` (`1024 × 2496`) | `4T` | `23.63` | `36.57` | `187.29` | `1.547x` | `7.925x` | `108.154` |
| `ffn_down` (`1024 × 2496`) | `8T` | `25.60` | `34.38` | `178.80` | `1.343x` | `6.984x` | `99.836` |
| `ffn_gate_up` (`2496 × 1024`) | `1T` | `55.02` | `93.55` | `600.87` | `1.700x` | `10.921x` | `46.455` |
| `ffn_gate_up` (`2496 × 1024`) | `4T` | `23.20` | `32.32` | `170.11` | `1.393x` | `7.331x` | `110.149` |
| `ffn_gate_up` (`2496 × 1024`) | `8T` | `17.29` | `26.81` | `150.39` | `1.551x` | `8.700x` | `147.860` |

### Matched-Vocabulary (`32,400` Rows) Multi-Projection Synthetic Sweep (`25` Trials)

Allocating every Scale-2 projection buffer separately without buffer aliasing compares three **vocabulary-matched (`32,400 × 896`)** arms alongside an explicit unmatched `65,536`-row ternary reference:

- **`Hone-0 v2` (`600-cell+8` core + `5`-trit `32.4k` vocab):** `21,966,976 B` (`20.9493 MiB` nominal).
- **Matched-`32.4k` `5`-trit ternary (like-for-like vocab throughout):** `18,881,344 B` (`18.0067 MiB` nominal).
- **Matched-`32.4k` `Q2_K` (`84 B / 256w` throughout):** `31,938,816 B` (`30.4592 MiB` nominal).
- *Unmatched `65.5k`-vocab `5`-trit ternary reference:* `24,978,368 B` (`23.8212 MiB` nominal; not used for the primary speedup ratio).

| Threads | `Hone-0 v2` (`32.4k`, `20.95 MiB`) | Matched `5`-Trit (`32.4k`, `18.01 MiB`) | Matched `Q2_K` (`32.4k`, `30.46 MiB`) | `v2` vs Matched `5`-Trit | `v2` vs Matched `Q2_K` | Unmatched `65.5k` `5`-Trit (`23.82 MiB`, ref) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1T` | `7,756.16 us` | `21,234.12 us` | `6,381.56 us` | `2.738x` | `0.823x` | `24,950.25 us` (`3.217x`) |
| `4T` | `3,460.35 us` | `8,583.06 us` | `2,029.18 us` | `2.480x` | `0.586x` | `9,092.30 us` (`2.628x`) |
| `8T` | `2,023.83 us` | `5,576.55 us` | `2,210.62 us` | `2.755x` | `1.092x` | `6,198.48 us` (`3.063x`) |

Against the like-for-like `32,400`-row `5`-trit ternary sweep, `Hone-0 v2` runs `2.48x–2.76x` faster across `1T`, `4T`, and `8T` while adding `2.94 MiB` of nominal weight allocation (`20.95 MiB` vs `18.01 MiB`). Against matched-`32.4k` all-VNNI `Q2_K`, keeping `Hone-0 v2`'s `32,400 × 896` vocabulary projection in scalar `5`-trit ternary leaves the aggregate sweep slower at `1T` (`0.823x`) and `4T` (`0.586x`), even though every individual `600-cell+8` core projection is `1.23x–1.71x` faster than `Q2_K`. At `8T`, `Hone-0 v2` reaches `2,023.83 us` vs `2,210.62 us` (`1.092x`) with `31.2%` smaller nominal weight allocation (`20.95 MiB` vs `30.46 MiB`). Because `20.95 MiB` lies below this host's `24 MiB` nominal L3 while `30.46 MiB` exceeds it, reduced LLC spillover at high thread counts is a plausible **hypothesis** for why the gap narrows and flips at `8T`, though establishing that mechanism would require hardware LLC/DRAM counters (`perf`) that this synthetic sweep does not collect. Vectorising the `5`-trit vocabulary decoder would directly address the `1T`/`4T` vocabulary bottleneck without expanding the `20.95 MiB` allocation.

## Verification and Reproduction

`verify_and_bench_sixhundred_cell.py` compiles `sixhundred_cell_c11.c` under:

- **ASan+UBSan** (`-fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror`) and **TSan** (`-fsanitize=thread -fno-sanitize-recover=all`), exercising 8-thread concurrent first-call initialization across `shc_get_lut_i8()`, `shc_get_codebook_f32()`, and `shc_init()`, odd-tail (`R = 67, C = 2,496`) GEMV paths, and malformed packed ternary bytes (`243`, `244`, `255`) placed across the 4-row unrolled path, tile tail, and final scalar row tail.
- **0-ULP parity and 5-seed distortion checks** between the independent pure-Python oracle, C11 scalar fallback, and C11 AVX-512 VBMI+VNNI (`1T/4T/8T`).
- **23-mutant R5 suite** split cleanly into `15` scalar/ISA-independent mutants (always executed and required to die on every target) and `8` AVX-512 VBMI+VNNI SIMD-only mutants:
  - On scalar-only builds (`--scalar-only`, or hosts without AVX-512 VBMI+VNNI such as GitHub-hosted `ubuntu-24.04` AMD EPYC 7763 runners), all `15/15` scalar/common mutants run and must be killed, while the `8` SIMD-only mutants are reported honestly as unavailable.
  - With `--require-simd` (run locally on AVX-512 VBMI+VNNI hardware or via the dedicated `verify-avx512-simd` `workflow_dispatch` job targeting an AVX-512 runner), AVX-512 VBMI+VNNI must be active and all `23/23` mutants (`15` scalar/common + `8` SIMD-only) must be killed. PR CI also compile-checks the AVX-512 VBMI+VNNI C11 translation unit with `-mavx512f -mavx512bw -mavx512vl -mavx512vbmi -mavx512vnni -Wall -Wextra -Werror`.

```bash
# Deterministic native verification (byte-identical JSON across -I -B, -I -O -B, and -I -B -W error)
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py

# Explicit scalar-only target verification (15/15 scalar/common mutants killed; 8 SIMD mutants reported unavailable)
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py --scalar-only

# Strict AVX-512 VBMI+VNNI SIMD coverage gate (23/23 mutants killed)
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py --require-simd

# Re-run live 1T / 4T / 8T synthetic Scale-2 projection sweep (with matched 32.4k ternary baseline)
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py --run-bench --require-simd
```
