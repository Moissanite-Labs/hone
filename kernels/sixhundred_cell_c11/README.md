# Register-Resident C11 AVX-512 `600-Cell+8` (`2.0000 bpw`, `1 KiB` LUT) Kernel

Packing four weights into one byte (`2.0000 bpw`) usually forces an unattractive choice between independent `2`-bit scalar levels (`{-1.51, -0.45, +0.45, +1.51}`) that waste spherical volume in $\mathbb{R}^4$ and multi-kilobyte vector codebooks that spill out of registers into L1D port contention. On $S^3 \subset \mathbb{R}^4$, the `120` vertices of the regular `600-cell` ($2I \subset \mathrm{SU}(2)$) saturate the Coxeter–Few–Rogers simplex covering bound with worst-case squared cosine $\frac{7 + 3\sqrt{5}}{16} \approx 0.8568$, and adding `8` antipodal deep-hole vertices from the dual `120-cell` fills a `7`-bit directional budget (`128` unit directions) so that the remaining bit in each byte can select a two-level $\chi_4$ radial gain (`{1.356056, 2.430043}`). Because `256` states in $\mathbb{R}^4$ occupy exactly `256 × 4 B = 1,024 B` (`1.000 KiB`) when quantised to signed `int8` (or `+128`-biased `uint8`), the entire codebook fits permanently inside `16` AVX-512 `ZMM` registers (`4` coordinate planes × `4` registers per plane), turning decode into in-register `vpermt2b` byte permutations fed directly into `vpdpbusd` VNNI dot products without touching L1 data cache for table lookups.

## Codebook Geometry and Register Execution

Each packed byte `b = (g << 7) | dir7` indexes one `4D` vector $c_b \in \mathbb{R}^4$:

1. **Directional shell (`dir7` $\in \{0,\dots,127\}$):** `8` signed coordinate axes ($\pm e_i$), `16` half-integer vertices ($\frac{1}{2}(\pm 1, \pm 1, \pm 1, \pm 1)$), `96` even permutations of $\frac{1}{2}(\pm \varphi, \pm 1, \pm \varphi^{-1}, 0)$ with $\varphi = \frac{1+\sqrt{5}}{2}$, and `8` antipodal deep holes proportional to $\pm(7+3\sqrt{5}, \pm(1+\sqrt{5}), \pm(1+\sqrt{5}), \pm(1+\sqrt{5}))$ with an even number of minus signs on the last three coordinates.
2. **Radial $\chi_4$ shell (`g` $\in \{0, 1\}$):** Two radial levels $\{1.356056, 2.430043\}$ scaled by `Q_SCALE = 52.0` and rounded to signed `int8` (`[-126, +126]`), with canonical `1,024 B` LUT SHA-256 `88020fd70bde699f4813711d554133be5915ee1b9d819bdfa499980e4211e04d`.
3. **In-register AVX-512 VBMI + VNNI inner loop (`sixhundred_cell_c11.c`):** A `64`-byte load of packed indices (`256` weights across `64` `4D` blocks) reconstructs all four `+128`-biased `uint8` coordinate planes through two `_mm512_permutex2var_epi8` (`vpermt2b`) instructions and one `bit-7` mask blend per plane, interleaves `(c0, c1, c2, c3)` in register (`vpunpcklbw`/`vpunpckhbw`, `vpunpcklwd`/`vpunpckhwd`), and accumulates four rows simultaneously with `_mm512_dpbusd_epi32` (`vpdpbusd`), subtracting $128 \sum_j x_{q,j}$ once per row at epilogue so the C11 scalar fallback and the AVX-512 VBMI+VNNI path agree to `0` ULP.

## Multi-Seed Distortion Verification (`5` Seeds, `1,024 × 1,024` Gaussian Projections)

Across five independent seeds (`42`, `137`, `2026`, `202612`, `99991`), `600-cell+8` (`2.0000 bpw` payload, `2.03125 bpw` including one `FP32` row scale per `1,024` columns) lowers mean squared error on every seed relative to both `5`-trit packed `Hone-0` ternary (`1.6000 bpw`) and equal-bit scalar `2`-bit Lloyd–Max (`2.0000 bpw`), while trailing `Q2_K` (`84 B / 256w = 2.6250 bpw`), which spends `31.25%` more bits on `16`-weight affine scales and minima:

| Seed | `600-Cell+8` (`2.00 bpw`) MSE | `Hone-0` Ternary (`1.60 bpw`) MSE | Scalar `Q2` (`2.00 bpw`) MSE | `Q2_K` (`2.625 bpw`) MSE | vs Ternary | vs Scalar `Q2` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `42` | `0.105978` | `0.191764` | `0.117540` | `0.076272` | `-44.74%` | `-9.84%` |
| `137` | `0.105897` | `0.191347` | `0.116847` | `0.076172` | `-44.66%` | `-9.37%` |
| `2026` | `0.105842` | `0.191571` | `0.117316` | `0.076340` | `-44.75%` | `-9.78%` |
| `202612` | `0.105645` | `0.191352` | `0.116853` | `0.076207` | `-44.79%` | `-9.59%` |
| `99991` | `0.105789` | `0.191683` | `0.117611` | `0.076392` | `-44.81%` | `-10.05%` |

## Scale-2 Layer Latency and `24 MiB` L3 Residency Benchmark

Measured on an 8-core AVX-512 VBMI+VNNI CPU (`24 MiB` L3, `gcc -O3 -march=native -Wall -Wextra -Werror`) using a lock-free leader-rescue worker pool so OS thread preemption under multi-tenant load cannot stall barrier synchronization:

### Individual Scale-2 Core Projections (Median $\mu\mathrm{s}$)

On every core transformer projection and every thread count (`1T`, `4T`, `8T`), `600-cell+8` outruns both `5`-trit ternary `Hone-0` (`5.68x–19.75x`) and `84 B` `Q2_K` (`1.23x–2.53x`) because `4`-weight bytes avoid `256`-column `Q2_K` super-block padding (for example on `K = 2,496`, where `2,496 % 256 != 0` pads `Q2_K` to `2,560` columns while `2,496 % 4 == 0` wastes zero bytes) and decode in registers without per-subblock `4`-bit scale/min extraction:

| Projection (`R × C`) | Threads | `600-Cell+8` ($\mu\mathrm{s}$) | `Q2_K` VNNI ($\mu\mathrm{s}$) | `Hone-0` `5`-Trit ($\mu\mathrm{s}$) | vs `Q2_K` | vs `Hone-0` | `600-Cell+8` (`GW/s`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `attn_q_o` (`1024 × 1024`) | `1T` | `34.65` | `72.43` | `478.62` | `2.090x` | `13.812x` | `30.260` |
| `attn_q_o` (`1024 × 1024`) | `4T` | `43.56` | `62.55` | `247.20` | `1.436x` | `5.675x` | `24.070` |
| `attn_q_o` (`1024 × 1024`) | `8T` | `32.67` | `57.53` | `217.51` | `1.761x` | `6.658x` | `32.100` |
| `ffn_down` (`1024 × 2496`) | `1T` | `142.88` | `175.98` | `1070.64` | `1.232x` | `7.493x` | `17.889` |
| `ffn_down` (`1024 × 2496`) | `4T` | `79.68` | `179.98` | `661.08` | `2.259x` | `8.296x` | `32.075` |
| `ffn_down` (`1024 × 2496`) | `8T` | `85.14` | `173.76` | `569.18` | `2.041x` | `6.686x` | `30.021` |
| `ffn_gate_up` (`2496 × 1024`) | `1T` | `75.98` | `192.03` | `1500.45` | `2.527x` | `19.749x` | `33.640` |
| `ffn_gate_up` (`2496 × 1024`) | `4T` | `73.18` | `157.02` | `762.26` | `2.146x` | `10.416x` | `34.926` |
| `ffn_gate_up` (`2496 × 1024`) | `8T` | `69.54` | `106.95` | `468.13` | `1.538x` | `6.732x` | `36.756` |

### Full Physical Scale-2 Model Footprint Pass (`24.000 MiB` L3 Boundary)

Allocating every Scale-2 tensor physically without buffer aliasing exposes the cache-boundary trade-off between core `600-cell+8` weights (`15,709,952 B`) and the `32.4k` hybrid ternary memory/vocabulary projections (`6,257,024 B`):

- **`Hone-0 v2` (`600-cell+8` core + `5`-trit `32.4k` vocab):** `21,966,976 B` (`20.9493 MiB < 24.0000 MiB` L3).
- **`Hone-0` (`5`-trit ternary throughout, `65.5k` vocab):** `24,978,368 B` (`23.8212 MiB`).
- **Matched-`32.4k` `Q2_K` (`84 B / 256w` throughout):** `31,938,816 B` (`30.4592 MiB > 24.0000 MiB` L3; `41.0771 MiB` at `65.5k` vocab).

| Threads | `Hone-0 v2` (`20.95 MiB`, L3-resident) | `Hone-0` (`23.82 MiB`, `5`-trit) | `Q2_K` (`30.46 MiB`, L3-spill) | `Hone-0 v2` vs `Hone-0` | `Hone-0 v2` vs `Q2_K` |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `1T` | `50,439.18 us` | `61,147.17 us` | `29,597.49 us` | `1.212x` | `0.587x` |
| `4T` | `10,598.12 us` | `24,519.04 us` | `15,585.56 us` | `2.314x` | `1.471x` |
| `8T` | `9,654.34 us` | `20,928.23 us` | `13,446.60 us` | `2.168x` | `1.393x` |

At `1T`, the `32,400 × 896` vocabulary projection remains in scalar `5`-trit ternary inside `Hone-0 v2` so the full checkpoint stays under `21 MiB`, making single-thread compute slower than an all-VNNI `Q2_K` pass (`50.44 ms` vs `29.60 ms`) even though every `600-cell+8` core layer is `1.23x–2.53x` faster than `Q2_K`. Once four or eight threads saturate cache bandwidth, `Q2_K`'s `30.46 MiB` footprint spills past the `24 MiB` L3 boundary into DRAM while `Hone-0 v2`'s `20.95 MiB` stays L3-resident, turning the full pass into a `1.471x` (`4T`) and `1.393x` (`8T`) win over `Q2_K` alongside a `2.314x` (`4T`) and `2.168x` (`8T`) win over `Hone-0` ternary. Replacing the `5`-trit vocabulary decoder with a SIMD base-3 table lookup would remove the `1T` vocabulary bottleneck without expanding the `20.95 MiB` footprint.

## Verification and Reproduction

`verify_and_bench_sixhundred_cell.py` compiles `sixhundred_cell_c11.c` under both `-fsanitize=address,undefined -fno-sanitize-recover=all` and `-O3 -march=native -Wall -Wextra -Werror`, verifies `0`-ULP bit-exact floating-point output parity between the independent pure-Python oracle, C11 scalar fallback, and C11 AVX-512 VBMI+VNNI (`1T/4T/8T`) across odd-tail (`R=67, C=2496`) and Scale-2 shapes, and kills `18/18` mutation probes covering VBMI high-gain blending, plane lookup tables, `+128` VNNI bias subtraction, tail masking, $\chi_4$ radial gains, `600-cell` golden-ratio and `120-cell` deep-hole coordinates, `4`-row unrolling, base-3 unpacking, and `Q2_K` nibble extraction.

```bash
# Deterministic offline verification (byte-identical JSON across -I -B, -I -O -B, and -I -B -W error)
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py

# Re-run live 1T / 4T / 8T Scale-2 layer and 20.949 MiB L3 residency benchmarks
CUDA_VISIBLE_DEVICES="" python3 -I -B kernels/sixhundred_cell_c11/verify_and_bench_sixhundred_cell.py --run-bench
```
