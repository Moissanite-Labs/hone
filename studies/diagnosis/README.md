# Why the readout failed

Sorting the 256 byte rows by norm before fitting E8-15 removed **96% of the penalty from quantising the head alone** on both Shakespeare and code. The unquantised logits are invariant to the row order once the permutation is undone. The quantised logits depend on which rows share a scale.

At seed 17, applying E8-15 to all five matrices added **0.95157** bits per byte on Shakespeare and **0.90925** on code. Averaged over seeds 17, 61 and 103 the damage was larger, **1.50591** and **1.69671**. The dynamic v2 FP32 checkpoints store the training masters. The v2 forward pass already rounds the embeddings, gates, biases and linear maps to signed bytes and the refinement edges to ternaries.

## A scale shared by unrelated bytes

A row of the head has 120 weights. The original encoder fits a scale to 1,024 consecutive weights, so rows for common bytes can share a scale with rows for bytes absent from training. On seed 17 the median norms of seen and unseen rows were 110.2 and 332.2 on text and 135.9 and 367.4 on code in integer units. The group containing the space character spans parts of rows 25 through 34. Space alone accounts for 15.3% of the text and 27.0% of the code training bytes.

For a vector of eight weights $w$ and a scale $s$, the doubled E8 code $c$ minimises $\|w-sc\|^2$. Zero wins whenever $2 w^\top c \le s \|c\|^2$ for every available nonzero code, with ties going to zero. Raising $s$ expands this region. On seed 17 only 16 of the space row's 120 weights survive on text and 24 on code. The reconstructed row retains 32% and 45% of its amplitude along the original direction. The entire text row for a full stop goes to zero. The space row itself disappears on code at seeds 61 and 103 and on text at seed 103.

Scalar INT2 has a different failure mode. Its levels $\{-3s,-s,s,3s\}$ force a minimum magnitude of $s$. With the same grouping, the space row norm grows to 1.97 times its original size on text and 1.71 times on code at seed 17.

Changing just the space row to its E8 reconstruction at seed 17 takes test BPB from 2.55446 to 3.38580 on text and from 2.04425 to 2.85171 on code. After sorting and quantisation, the space row retains 91 to 104 nonzero weights across the six fits. This changes which rows compete for scale, with the dictionary, scale count and hidden state held fixed.

Each entry is mean test BPB over three fits at 128-byte resets. Lower is better.

| Intervention | Shakespeare | Code |
|---|---:|---:|
| Original v2 | 2.55694 | 2.02691 |
| E8 body | 2.63642 | 2.17323 |
| E8 head | 4.09666 | 3.65555 |
| E8 body and head | 4.06285 | 3.72362 |
| E8 head, parallel component alone | 3.93988 | 3.45145 |
| E8 head, orthogonal component alone | 2.69405 | 2.09962 |
| E8 head, space alone | 3.66806 | 3.60068 |
| E8 head, mean shift removed | 3.48272 | 2.52104 |
| E8 head directly from master | 4.09769 | 3.66526 |
| E8 head, block Hadamard | 4.54309 | 3.34150 |
| E8 head, norm sort | 2.61838 | 2.09172 |
| E8 head, per-row scale | 2.60925 | 2.08435 |
| INT2 body | 2.65804 | 2.20408 |
| INT2 head | 3.33201 | 2.70288 |
| INT2 body and head | 3.32646 | 2.82977 |
| INT2 head, space alone | 3.16155 | 2.56310 |
| INT2 head, mean shift removed | 3.09167 | 2.34582 |
| INT2 head, norm sort | 2.61218 | 2.08273 |
| E8 body and head, norm sort on head | 2.72717 | 2.27122 |
| E8 body and head, per-row head scales | 2.71723 | 2.26617 |
| E8 body and head, ridge and per-row head scales | 2.68065 | 2.20526 |

“Head” changes only the readout. “Body” changes the four feed-forward maps. For the parallel and orthogonal controls, split each row error $e=q-w$ into $e_{\parallel}=w(w^\top e)/(w^\top w)$ and $e_{\perp}=e-e_{\parallel}$. Add only the specified component to $w$. The space control changes only row 32. The mean control subtracts the logit shift estimated from the mean calibration state. Cross-entropy is nonlinear, so these interventions do not sum to the total penalty. The Hadamard control rotates the first three groups of 32 channels in both inputs and weights, retaining the last 24 unchanged.

## What the states contribute

For a head error $E$ and a state $x$, the exact logit error is $E x / 4096$. If $H = X^\top X/N$, mean squared logit vector error is $\mathrm{tr}(E H E^\top)/4096^2$. This second moment is the curvature of squared reconstruction loss up to a scalar. It differs from the Hessian of cross-entropy. All six calibration matrices for the original head had rank 120 of 120. Their largest eigenvalue accounted for 23–30% of the trace, with condition numbers of 595–1109. The same ridge rule below reduced these to 142–200. The observed state distribution amplifies some errors, but even with the states held fixed, changing the grouping removes most of the loss.

The largest outliers and poorest conditioning need not identify the sensitive projection. On Shakespeare at seed 17, input kurtosis at the second down projection was 34.63, compared with 2.76 at the readout. Its input condition number was 7,208, compared with 1,109 at the readout. Yet replacing all four body maps cost just 0.08612 BPB where replacing the readout cost 0.90076. Squared error across all 256 logits gives equal weight to rows with very different effects on the softmax.

For target byte $y$, original probabilities $p$ and logit error $e$, the exact change in bits is $[\log(\sum_i p_i\exp(e_i))-e_y]/\log 2$. The term for the target matters even at first order. This is why an error in a single frequent row can dominate many larger reconstruction errors.

For the last intervention, let $X$ be the original head inputs and $Z$ the inputs after replacing the four body maps with E8. Solve for $\Delta$ in FP64 and encode the rows of $W+\Delta$ independently, using one FP16 scale per byte.

$$
(Z^\top Z/N + aI)\Delta^\top = Z^\top(X-Z)W^\top/N,
\qquad a=0.15\,\mathrm{tr}(Z^\top Z/N)/120.
$$

This minimises $\|Z(W+\Delta)^\top-XW^\top\|_F^2/N+a\|\Delta\|_F^2$. The regulariser keeps the correction small where few states constrain it. Only 64 windows of 128 **training** inputs, selected with RNG seed 711, enter the fit. The test set contributes no scale or calibration data. These interventions are exploratory. An earlier pilot inspected a test subset with validation windows for calibration.

These are v2 interventions. The original E8 payload costs 139,536 bytes. A byte per permutation entry would add 256 bytes. Replacing 30 FP32 scales with 256 FP16 row scales instead gives 139,928 bytes. These are layout calculations for the reconstructed arrays. The scalar INT2 control at unchanged width costs 145,176 bytes. The v3 deployment comparison measures its own serialised files separately.

## Reproduction

Run from the repository root after recovering the byte splits with [the data preparation script](../prepare.py). The training command builds the six reference checkpoints locally. Skip it if those masters are already available. Supply local source files matching the manifest. No checkpoints are distributed. For a text-only run append `--task text` to both diagnosis commands.

```bash
export HONE_DATA=build/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
make build/mix.so
python -m studies.diagnosis.fit_v2 build/v2
python -m studies.diagnosis.trace_v2 build/v2 build/diagnosis.json
python -m pytest -q tests/test_diagnosis.py
```

[Results](results.json) include master and window digests, per-seed scores, SNR in dB, Pearson kurtosis, clipping, peak and channel RMS ratios, numerical ranks and condition numbers. Grid SNR compares FP32 shadows in forward units with the integer grid. E8 and INT2 SNR use the grid as reference. Output SNR holds the input fixed at its original value. Transition projections use converged inputs. The rank threshold is $10^{-12}$ times the largest eigenvalue. The text test has 60,288 targets. Two generated encoding tables contribute 48,000 of 94,208 code targets.
