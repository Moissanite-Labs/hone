# The codebook ordering reverses before the layer is full width

At H16 the shifted codebook loses to both box-shaped comparators on the outlier sample. At H64 it passes the scalar quantiser but not rectangular E8. By H256 it passes both, and the margin widens at H512. The single-impulse counterexample still holds: increasing the block size changes how many contributions can meet in a coordinate, not whether a solitary impulse has equal-magnitude Hadamard coefficients.

| Width | Uniform INT2 MSE | Rectangular E8 MSE | Shifted E8P16 MSE |
|---|---:|---:|---:|
| None | 1.157371016 | 1.039275064 | **0.761366967** |
| 16 | 0.484405586 | **0.444363000** | 0.555351318 |
| 64 | 0.353429779 | **0.319218843** | 0.334043917 |
| 256 | 0.315260832 | 0.285130537 | **0.262163541** |
| 512 | 0.307703461 | 0.277559295 | **0.248198826** |

The empirical excess kurtosis falls from 42.1684 unrotated to 2.7422, 0.6063, 0.1285 and 0.0429 across these widths (Gaussian: zero). That supports the proposed change in marginal shape; matching a fourth moment does not establish a Gaussian joint distribution.

All three raw and H16 fractions reproduce the frozen controls. Calibration uses 1,024 blocks and testing uses the original 10,000 eight-weight blocks in order. Since 80,000 is not divisible by 256 or 512, each split is tiled cyclically just far enough to close the final transform: two traversals at H256, four at H512. This uses every original coordinate with the same multiplicity; it does not produce more independent observations. All eight outputs of every codeword count. Each codec fits its own scale on calibration alone. Hadamard sums stay integer; the raw scale grid is rounded in numerator units, and normalised squared error divides by the block width. In particular there is no rational approximation to `sqrt(512)` in the reported MSE.

On the deployment package, the input width is **1,024**, not 512. The rows below give `INT2 / rectangular / shifted` MSE in units of **1e-5**; use `rotation.json` and `full_width.json` for every fraction and fitted numerator step. Each projection contributes eight calibration rows and 32 disjoint test rows, unpacked from its five-trit payload and multiplied by its actual binary32 row scales. Transforms run along the input dimension and never cross rows.

| Width | Block 0 Q | Block 3 V | Block 5 MLP gate |
|---|---|---|---|
| None | 5.879 / 5.131 / 6.251 | 7.282 / 6.030 / 7.409 | 6.510 / 5.657 / 7.044 |
| 16 | 9.395 / 7.946 / 6.627 | 11.003 / 9.485 / 7.704 | 10.539 / 8.933 / 7.409 |
| 64 | 9.221 / 8.445 / 6.933 | 10.583 / 9.666 / 8.019 | 10.251 / 9.423 / 7.778 |
| 256 | 9.420 / 8.608 / 7.155 | 10.469 / 9.400 / 8.052 | 10.329 / 9.268 / 7.830 |
| 512 | 9.400 / 8.536 / 7.302 | 10.703 / 9.520 / 8.065 | 10.176 / 9.187 / 7.788 |
| 1,024 | 9.376 / 8.468 / 7.331 | 10.664 / 9.558 / 8.072 | 10.177 / 9.145 / 7.736 |

Beating another codec **at the same rotation** is not the same as improving upon no rotation. Unrotated rectangular E8 has lower error on all three deployed tensors than shifted E8P16 at H512. These are already ternarised weights, not samples from a dense master.

## Which projections earn four more bits?

The package has 130,654,692 parameters; 49 packed matrices account for 122,159,104 of them. Upgrading a matrix costs one extra bit per two weights. The hybrid also pays for **both** decoder tables and all **478,976 bytes** of row scales.

| Allocation | 16-bit matrices | Packed core including scales and tables | MiB |
|---|---:|---:|---:|
| All 12 | 0 | 23,383,936 B | 22.300659 |
| All attention Q/K/V/O | 24 | 24,369,024 B | 23.240112 |
| Least weight SSE through 23.8 MiB | 15 | 24,954,752 B | 23.798706 |
| Least weight SSE strictly below 24 MiB | 17 | 25,163,648 B | 23.997925 |
| All 16 | 49 | 31,020,800 B | 29.583740 |

`allocation.json` gives all 1,027 nondominated byte/SSE pairs and an actual layer mask for each. The objective is additive **weight** SSE at inherited row scales; a smaller reconstruction error need not give a smaller logit error. The 23.8 MiB allocation spends many of its upgrades on MLPs rather than on attention. The attention core has 796,800 bytes of capacity to spare, but embeddings and auxiliaries take another 8,661,136 bytes: **31.500015 MiB** before activations. No whole-model cache fit follows.

If "core" includes **all non-embedding parameters**, add 239,760 auxiliary bytes. The forward also holds two normalised copies of the memory keys (131,072 bytes). Counting both charges, the attention hybrid is still **24,739,856 B = 23.593765 MiB**, but the 23.8 MiB matrix allocation no longer fits. `footprint.json` gives the optimal weight-SSE allocation under each interpretation. These counts exclude activations, context and interpreter objects.

For a separate measure of sensitivity, we switched each of the 49 matrices individually from 12 to 16 bits and ran the full decoder, keeping the inputs and all other matrices fixed. `sensitivity.json` contains 53 measured configurations on eight calibration targets from two windows disjoint from the quality test. Eight configurations survive the byte/KL comparison relative to the deployed ternary decoder. In that small calibration test the first block's MLP up-projection alone reduces KL from 3.814 to 3.239 nats for 161,792 additional bytes. This is a frontier among **measured configurations**, not a claim to have solved an additive optimisation over nonlinear logits.

## Does it still predict the next token?

**No hybrid passes the quality gate.** All six arms see the same four 32-target windows of held-out WikiText-103, with independent decoder state per window, teacher forcing and no early exit. The vocabulary is trained only on the prescribed training documents; the 293,221 validation IDs reproduce digest `9124f9c90dc048b72e3445d414669ad71c1cffcbd849245ff80dd8a5677f8974`. The 128 targets are a pilot, not a corpus-wide perplexity estimate.

| Core | PPL | KL(reference to arm), nats/target | Top-1 matches / 128 |
|---|---:|---:|---:|
| FP16 reconstruction | 36.033890 | 0 | 128 |
| Deployed ternary | **36.036407** | 0.000000134 | 128 |
| All 12 | 1,427.950481 | 3.653443 | 28 |
| Attention hybrid | **783.701070** | **3.044384** | 30 |
| 23.8 MiB frontier hybrid | **313.145849** | **2.129721** | 41 |
| All 16 | 75.515791 | 0.681600 | 70 |

The reference reconstructs the deployed projection weights, rounds them to FP16 and accumulates in FP32; it is **not** an original FP16 master. All arms retain the same embeddings and auxiliaries. The ternary path uses the upstream kernel; the shifted paths use inherited scales and INT8 activations. This compares deployable paths, not weight-only perturbations with identical activation arithmetic. The rotation study and the forward experiment are separate: no online FWHT or retraining is applied to these transcodes.

The archived four-position reference predicts `384, 1748, 332, 240`; both the reconstructed and deployed ternary paths match all four. Neither hybrid matches any. The shifted path can track the represented weights well enough for its C integer dots to agree with the decoded-vector oracle while still changing what the network predicts. The verdict is **FALSIFIED** for promotion, not a failure of the wide-block geometry. No remote job was submitted.

The AVX2, native VNNI and ASan/UBSan forwards produced byte-identical captures across all six arms (SHA-256 `74a25f3faaaaf095200166e540e6fe3b1d3f6290d9886315da0da3cb3a933d5c`). The instrumented C forward exited zero with no diagnostics; Python process leak detection was disabled. The exact rotation experiment also produced identical bytes in plain, optimised and warnings-as-errors isolated Python runs.

## What the routed readout saves

The replay reproduces the earlier result byte for byte. At both long prefixes the routed 12-bit snapshot preserves every dense prediction: 46/96 needle hits and 96/96 distractor hits. The causal eviction comparator gets 27/96 needles. Routing is supplied; discovering the address is not part of this measurement.

Both operators have **512 persistent bytes per skill**. The online operator keeps the upper triangle of its inverse in 144 bytes, its other dense factor in 256, and a 96-byte snapshot plus four-byte scale, leaving 12 spare. A query needs 100 B rather than 429 B: **4.29x less logical read traffic**. Refresh reads 400 B and writes 100 B. Charging one refresh to `n` queries gives `100 + 500/n` B/query, or **162.5 B/query and 2.64x** at the eight queries actually issued per skill and prefix. Twelve queries first reach 3x. Neither figure measures wall time or includes rank-update, routing or cache-line traffic.
