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

## Training from the same initialization

| Arm | Validation loss | Validation PPL | Training tokens/s | Avg W | J/train token | Wh, training |
|---|---:|---:|---:|---:|---:|---:|
| Dense (BF16 compute) | 6.55241743 | 700.937 | 24,319.02 | 62.863 | 0.00258495 | 0.055146 |
| Ternary QAT | 6.49170441 | 659.647 | 20,163.87 | 61.608 | 0.00305538 | 0.065181 |
| Native Shifted E8P16 + FWHT QAT | 6.57312417 | 715.602 | 8,020.65 | 53.732 | 0.00669916 | 0.142915 |

This is a separate 15.73M-parameter decoder, not a QAT run on SmolLM2. The three arms used the same initialization, batch order and 300 updates, with the vocabulary matrix left dense. Native E8P16 loses to ternary on both validation PPL and training throughput. The training budgets match; the storage rates do not. The PTQ result does not rescue the QAT hypothesis, and neither pilot establishes the ordering at convergence.

We integrated NVML board-power readings over scoring (0.137653 Wh) and training (0.263242 Wh), not setup, validation or the entire job. Inference used dense arithmetic with reconstructed weights, not a packed decoder. Two L4 attempts consumed an estimated $0.03044 in compute, including the failed first attempt; this is not an invoice.
