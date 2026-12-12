# $S_5$-Irrep Two-Bank Gate Decomposition (`421K`) and the Mixed Readout Cure for `Hone-XE`

In the two-bank `(28, 6, 120)` byte-routed gate table (`bank.h`), the six gate slots per bank slot do not transform under a single transitive group action. Slots `w = 0..4` (`(val & 32) != 0`, printable ASCII and upper bytes with bit 5 set) permute under $S_5$ adjacent-wire swaps (`pt = 1..5`), splitting as $\mathbb{R}^5 = \mathbf{1}_{\mathrm{triv}} \oplus V_{\mathrm{std}}^{(4)}$, whereas slot `w = 5` (`(val & 32) == 0`, control bytes, newlines, and whitespace with bit 5 clear) is an $S_5$-invariant byte-`bit5=0` singlet. Parameterizing all six slots directly in the coordinate basis lets AdamW step at full learning rate along the four zero-sum standard-irrep directions $V_{\mathrm{std}}^{(4)}$ before long-lag wire transport stabilizes; conversely, imposing a six-slot zero-sum constraint corrupts the `w = 5` singlet.

`S5-Irrep v2` parameterizes the five transported wires through the exact $4 \times 5$ orthonormal Helmert basis $H_5$ ($H_5 H_5^\top = I_4$, $H_5 \mathbf{1}_5 = 0$),
$$G[j, 0..4] = G_{\mathrm{inv}}[j] + \sigma(\beta_j)\, H_5^\top G_{\mathrm{std4}}[j], \qquad G[j, 5] = G_{\mathrm{bit5}}[j],$$
matching `Dynamic v2`'s step-0 function byte-for-byte at $G_{\mathrm{std4}} = 0$ (`8.123232` text / `8.244165` code BPB) while damping AdamW's scale-free step size inside $V_{\mathrm{std}}^{(4)}$ by $\sigma(\beta_j)$, and folding losslessly at deployment into the exact **`421,680`-scalar** `INT8` table (`0` extra runtime bytes or MACs).

---

## 1. Matched `421K` (`421,680` Deployed Scalars, `d = 120, f = 688`, Seed `17`) Evaluation

| Domain (`T = 128`, `1,400` steps, `716,800` target bytes) | `RoPE` (`421,680`) | `Dynamic v2` (`421,680`) | `Stationary v2` (`421,680`) | **`S5-Irrep v2`** (`421,680` deployed) | Learned Gate Spectrum (`S5-Irrep v2`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Shakespeare Val / Test BPB** | `— / 2.724230` | `2.453254 / 2.554456` | `2.458408 / 2.543858` | **`2.450815` (1st) / `2.545055`** | $\bar\alpha_{\mathrm{recent}} = 0.240, 0.264 > \bar\alpha_{\mathrm{keyed}} = 0.193, 0.186$; $\mathrm{RMS}_{\mathrm{inv}}/\mathrm{RMS}_{\mathrm{std}} = 29.97/3.04$ (`9.85×`) |
| **Source Code Val / Test BPB** | `— / 2.195202` | `2.483470 / 2.044252` | `2.490168 / 2.029301` | **`2.487393` (< Stat) / `2.048975`** | $\bar\alpha_{\mathrm{recent}} = 0.249, 0.260 > \bar\alpha_{\mathrm{keyed}} = 0.235, 0.213$; $\mathrm{RMS}_{\mathrm{inv}}/\mathrm{RMS}_{\mathrm{std}} = 30.78/3.34$ (`9.23×`) |

- **Shakespeare (`text`):** `S5-Irrep v2` takes first place on held-out validation (`2.450815 < 2.453254 < 2.458408`), closes **`88.7%` of the test `Dynamic - Stationary` gap** (`2.545055` vs. `2.554456` / `2.543858`), and outperforms matched `RoPE` by **`-0.179175 BPB`**. Across both stages, learned $\sigma(\beta_j)$ automatically damps long-lag keyed slots below recent shift-register slots.
- **Source Code (`code`, honest boundary):** `S5-Irrep v2` beats `Stationary v2` on validation (`2.487393 < 2.490168`) and outperforms `RoPE` on test by `-0.146227 BPB`, while scoring `2.048975` on the codec-heavy test split (`2.044252` Dynamic / `2.029301` Stationary). Inspecting `bank.h:30` shows why `Stationary v2` gains an extra edge on generated numeric tables: when wire swaps are disabled (`stationary = 1`), `pt[j] = 1 + ((t >> (l ? 1 : 2)) % 5)` ceases to carry relative transport history and becomes an **unscrambled 5-bucket static byte-identity hash**, which $S_5$ transport mixes and which damping $V_{\mathrm{std}}^{(4)}$ alone does not re-create.

---

## 2. Why `All-E8` (`Hone-XE`) Loses `+0.95 BPB` and How `162,936 B` `INT8` / `148,600 B` `INT4`-Row Readout Cures It

Post-training `E8-15` quantization (`31,361`-word Gosset lattice codebook, `15` bits per `8` weights plus one `FP32` scale per `1,024` flat weights) shrinks the `414,480 B` `INT8` model to `139,536 B`, but degrades `Dynamic v2` by `+0.9516 BPB` on Shakespeare (`2.554456 -> 3.506028`) and `+0.9092 BPB` on Code (`2.044252 -> 2.953497`).

The failure is concentrated in the final `[256, 120]` readout (`30,720` weights, `8.5%` of linear parameters). Flattening `[256, 120]` into `1,024`-weight blocks forces **`1024 / 120 = 8.533` consecutive vocabulary rows** to share a single scalar scale, coupling high-norm frequent ASCII rows with adjacent low-norm control or rare-byte rows. Unlike hidden projections—whose errors pass through `/ 128` rounding and clamped `INT8` ReLU gates—readout quantization noise $\varepsilon_c$ enters the softmax log-partition function $\log \sum_{c=0}^{255} e^{\ell_c + \varepsilon_c}$ directly, where Jensen's inequality turns tail scale distortion into an irreversible $+\frac{1}{2}\mathrm{Var}_p(\varepsilon)$ KL penalty.

| Export Recipe (`d = 120, f = 688`, `53,520 B` fixed prefix) | Total Bytes | `Dynamic v2` Text BPB ($\Delta$, Cured) | `S5-Irrep v2` Text BPB ($\Delta$, Cured) | `Dynamic v2` Code BPB ($\Delta$, Cured) | `S5-Irrep v2` Code BPB ($\Delta$, Cured) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All `INT8` (QAT Grid)** | `414,480 B` | `2.554456` (`0.0000`) | **`2.545055`** (`0.0000`) | `2.044252` (`0.0000`) | `2.048975` (`0.0000`) |
| **All `E8-15` (`Hone-XE`)** | `139,536 B` | `3.506028` (`+0.9516`) | **`3.362977`** (`+0.8179`) | `2.953497` (`+0.9092`) | **`2.636632`** (`+0.5877`) |
| **`E8-15` Hidden + `INT8` Readout** | **`162,936 B`** (`-60.7%`) | **`2.640576`** (`+0.0861`, **`90.95%`**) | **`2.640533`** (`+0.0955`, **`88.33%`**) | **`2.199113`** (`+0.1549`, **`82.97%`**) | **`2.210357`** (`+0.1614`, **`72.54%`**) |
| **`E8-15` Hidden + Per-Row `INT4` Readout** | **`148,600 B`** (`-64.1%`) | **`2.643898`** (`+0.0894`, **`90.60%`**) | **`2.645228`** (`+0.1002`, **`87.75%`**) | **`2.206153`** (`+0.1619`, **`82.19%`**) | **`2.216283`** (`+0.1673`, **`71.53%`**) |
| **`INT4-g128` Hidden + `INT8` Readout** | `259,680 B` (`-37.3%`) | `2.564686` (`+0.0102`) | **`2.561230`** (`+0.0162`) | `2.058823` (`+0.0146`) | `2.062598` (`+0.0136`) |

Keeping just the `30,720` readout weights in `INT8` (`162,936 B`, `-60.7%` vs. `All-INT8`) cures **`90.95%` of `Hone-XE`'s text degradation and `82.97%` of its code degradation** (`88.33%` / `72.54%` on `S5-Irrep v2`, which already cuts raw `All-E8` degradation by `-0.1431` / `-0.3169 BPB`). Using per-row `INT4` on the readout (`group_size = 120 = 1` vocabulary row, `16,384 B` readout, **`148,600 B` total**, only `+9,064 B` above `All-E8`) eliminates cross-row scale sharing just as cleanly, curing **`90.60%` text and `82.19%` code**.

---

## 3. Standalone Verification (`WEIGHTS = 0`)

No binary checkpoints or `.so` artifacts are committed (`WEIGHTS = 0`). Run the deterministic stdlib verifier across all three isolated Python modes, compile and test the C11 router/adjoint kernel (`bank.h`, `mixer.c`, `mixer_test.c`), and run the PyTorch/NumPy QAT folding self-check:

```bash
python3 -I -B studies/s5_irrep_v2_readout_cure/verify_s5_irrep_readout_cure.py
python3 -I -O -B studies/s5_irrep_v2_readout_cure/verify_s5_irrep_readout_cure.py
python3 -I -B -W error studies/s5_irrep_v2_readout_cure/verify_s5_irrep_readout_cure.py

cc -std=c11 -O3 -Wall -Wextra -Werror \
  studies/s5_irrep_v2_readout_cure/mixer.c \
  studies/s5_irrep_v2_readout_cure/mixer_test.c -lm -o /tmp/hone_s5_mixer_test && /tmp/hone_s5_mixer_test && rm -f /tmp/hone_s5_mixer_test

CUDA_VISIBLE_DEVICES="" python3 -I -B studies/s5_irrep_v2_readout_cure/s5_irrep_v2_qat.py --selfcheck
```
