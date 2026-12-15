# Quantizing continuous weights

The earlier transcode had no continuous master. Here the starting point is the FP16 SmolLM2-360M checkpoint; quantizing every projection also changes the tied vocabulary matrix. We scored 64 next-token predictions from each of 128 seeded windows of WikiText-2 test. Top-1 counts agreement with the FP16 model, not accuracy against the text. These are sampled perplexities, not whole-corpus estimates.

## Rounding without error feedback

| Arm | Test PPL | KL(FP16 \|\| arm), nats/token | Top-1 / 8,192 | Avg W | J/token | Wh, scoring |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 36.965 | 0.000000 | 8,192 | 44.419 | 0.00968155 | 0.022031 |
| Ternary + FWHT | 2,902,815.203 | 10.968986 | 49 | 54.259 | 0.00687888 | 0.015653 |
| Uniform INT2 + FWHT | 98,695.137 | 7.951385 | 680 | 52.872 | 0.00688710 | 0.015672 |
| Rect-E8 + FWHT | 505,451.326 | 9.555755 | 70 | 52.211 | 0.00674335 | 0.015345 |
| Shifted E8P16 + FWHT | 49,316.401 | 7.090090 | 180 | 57.816 | 0.00722944 | 0.016451 |
| Shifted E8P16 + FWHT + PC-WSC | 5,406.277 | 5.002362 | 511 | 65.977 | 0.00845481 | 0.019239 |
| Hybrid E8P16/E8P12 + FWHT | 261,006.616 | 8.851844 | 45 | 57.062 | 0.00720151 | 0.016387 |
| Shifted E8P16 without FWHT (control) | 1,113,280.518 | 10.502371 | 27 | 60.261 | 0.00741553 | 0.016874 |

The shifted codebook with a wide Hadamard rotation beats uniform INT2 and rectangular E8 on PPL and KL. Scoring each word with a measured training-input Gram block plus 0.15 I brings PPL down to 5,406.277, still far from the FP16 reference at 36.965. Uniform INT2 retains more of the reference's top tokens. The Gram-weighted search took 40.543 s to quantize; that time is outside the scoring energy column.

## Blockwise error feedback

At the same damping, shifted E8P16 scores 120.510 PPL against 157.165 for rectangular E8 and 190.770 for uniform INT2. It also has the lowest KL of the three. **Verdict: PARTIAL.** The pass condition was to beat both controls on PPL and KL and score below 60 PPL. Even the best damping in the sweep does not reach 100.

We kept the FP16 checkpoint, row-scale search, wide Hadamard rotation and 8,192 test targets fixed. For each group of projections that shares an input, we estimated the full input Gram matrix on 128 separate 512-token windows of WikiText-2 **train**. We added `a * mean(diag(H))` to the diagonal, chose each eight-weight word under its conditional quadratic cost, then propagated its residual into the unquantized columns. The 0.01 rows are the matched comparison; the other two shifted-codebook rows vary damping only. The near-zero arm still has damping.

| Arm | Damping (a) | Test PPL | KL (nats/target) | Top-1 / 8,192 | Quantization (s) |
|---|---:|---:|---:|---:|---:|
| FP16 | n/a | 36.965 | 0 | 8,192 | n/a |
| Uniform INT2 | 0.01 | 190.770 | 1.750120 | 3,361 | 41.764 |
| Ternary | 0.01 | 1,112.374 | 3.461098 | 1,740 | 10.725 |
| Rect-E8 | 0.01 | 157.165 | 1.519920 | 3,539 | 42.417 |
| Shifted E8P16 | 0.000001 | 170.530 | 1.608808 | 3,529 | 43.369 |
| Shifted E8P16 | 0.01 | 120.510 | 1.253811 | 3,932 | 42.905 |
| Shifted E8P16 | 0.15 | 111.308 | 1.174345 | 3,748 | 43.281 |

Moving from 0.01 to 0.15 lowers PPL and KL but loses 184 top-token matches. The best PPL is 48.57 times lower than the earlier 5,406.277 without feedback. That comparison also changes the calibration set and Hessian treatment; it does not isolate error feedback. Neither run changes the separate QAT result.

| Arm | Damping (a) | Quant avg W | Quant Wh | Score avg W | Score Wh | Score J/target |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | n/a | n/a | n/a | 40.778 | 0.019815 | 0.00870766 |
| Uniform INT2 | 0.01 | 70.453 | 0.817330 | 67.235 | 0.017138 | 0.00753125 |
| Ternary | 0.01 | 59.124 | 0.176137 | 66.719 | 0.016650 | 0.00731700 |
| Rect-E8 | 0.01 | 70.443 | 0.829985 | 68.883 | 0.017125 | 0.00752559 |
| Shifted E8P16 | 0.000001 | 71.109 | 0.856654 | 68.832 | 0.017099 | 0.00751435 |
| Shifted E8P16 | 0.01 | 70.761 | 0.843333 | 68.944 | 0.017183 | 0.00755103 |
| Shifted E8P16 | 0.15 | 70.958 | 0.853089 | 68.309 | 0.017661 | 0.00776129 |

One L4 ran for 272 s at $0.80/hour: an estimated $0.06044444, not an invoice. The NVML windows cover 236.859 s at a time-weighted 69.917 W, or 4.600111 Wh including calibration (0.100912 Wh). We did not meter the whole job. [Full-precision arm measurements](blockwise-ptq.csv) separate quantization from scoring; the per-arm compute estimates count those two windows only. No checkpoint is included (`WEIGHTS=0`).

## Training from the same initialization

| Arm | Validation loss | Validation PPL | Training tokens/s | Avg W | J/train token | Wh, training |
|---|---:|---:|---:|---:|---:|---:|
| Dense (BF16 compute) | 6.55241743 | 700.937 | 24,319.02 | 62.863 | 0.00258495 | 0.055146 |
| Ternary QAT | 6.49170441 | 659.647 | 20,163.87 | 61.608 | 0.00305538 | 0.065181 |
| Native Shifted E8P16 + FWHT QAT | 6.57312417 | 715.602 | 8,020.65 | 53.732 | 0.00669916 | 0.142915 |

This is a separate 15.73M-parameter decoder, not a QAT run on SmolLM2. The three arms used the same initialization, batch order and 300 updates, with the vocabulary matrix left dense. Native E8P16 loses to ternary on both validation PPL and training throughput. The training budgets match; the storage rates do not. The PTQ result does not rescue the QAT hypothesis, and neither pilot establishes the ordering at convergence.

We integrated NVML board-power readings over scoring (0.137653 Wh) and training (0.263242 Wh), not setup, validation or the entire job. Inference used dense arithmetic with reconstructed weights, not a packed decoder. Two L4 attempts consumed an estimated $0.03044 in compute, including the failed first attempt; this is not an invoice.
