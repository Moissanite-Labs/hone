# Training Hone-X v3

Hone-X reads raw bytes. A target byte has exactly one prediction, so a summed cross-entropy in nats divided by the target count and by log(2) gives bits per byte. Use separate, disjoint training and validation streams. A stream is one file and the sampler can cross any boundary inside it. Split source documents before concatenation and keep the test set separate.

New CLI runs default to `--arch hone-persistent` (HX04). Use `--arch hone` to reproduce the original HX03 study. On restart the trainer reads the saved route if you omit `--arch`. Both safetensors exports and packed files identify their route. In Python use `HoneX(persistent=True)` or `ModelConfig("hone-persistent").build()` for HX04. Existing `HoneX()` calls keep HX03. Train on the intended route because the same gate positions read different bytes.

## Run on one GPU

Start with a Python environment containing CUDA-enabled PyTorch. Install the package from the repository root and run the two-step worker check for both architectures. This exercises compilation, BF16, fused AdamW, NVML, validation and export on a small synthetic input. The check needs a GPU with an NVML energy counter.

```bash
python -m pip install -e '.[telemetry,test]'
HONE_CUDA_SMOKE=1 python -m pytest -q tests/test_train.py -k cuda
```

For a paired run, put the two byte streams in `train.bytes` and `valid.bytes`. Each command uses the same seed, samples the same windows and applies 16,384 targets per optimiser step. The commands below are starting settings for a single H200.

```bash
for arch in hone rope
do
  python -m honex.train --train train.bytes --valid valid.bytes \
    --out "runs/$arch-150m" --arch "$arch" --preset 150m \
    --device cuda --bf16 --compile --nvml \
    --context 1024 --batch 4 --accum 4 --steps 10000 --seed 17 \
    --log-every 25 --save-every 500
done
```

For a quick CPU run, use `python -m honex.train --train train.bytes --valid valid.bytes --out runs/cpu --steps 3`. Both files need at least 129 bytes at the default context of 128. Training draws independent uniform windows with replacement. Validation covers each full non-overlapping block of targets once, resets context at each block and drops the final incomplete block.

| Preset | Channels | Layers | Hone-X parameters | RoPE parameters | Peak LR |
|---|---:|---:|---:|---:|---:|
| small | 120 | 2 | 312,240 | 312,120 | 0.003 |
| large | 192 | 2 | 1,264,512 | 1,264,320 | 0.003 |
| 10m | 384 | 8 | 10,094,592 | 10,082,688 | 0.0006 |
| 50m | 768 | 10 | 50,050,560 | 50,052,864 | 0.0004 |
| 150m | 1152 | 12 | 149,875,200 | 149,917,824 | 0.0003 |

The two models share depth, channel count and token schedule. Adjusting the RoPE feed-forward width brings parameter counts within 0.2%. The packed byte comparisons need their own widths and quantisers. Neither the presets nor these example learning rates establish a quality result at scale.

Hone-X uses integer grids in the forward pass with straight-through gradients. BF16 autocast can change the rounding of dot products. The trainer keeps FP32 masters and AdamW moments, accumulates loss gradients with the full step's byte denominator and clips once at norm 1. Validation uses eager FP32. RoPE uses causal scaled dot product attention with automatic backend selection. The GPU presets use 64 channels per head.

## Restart, measure and export

Each process prints JSON lines with split hashes, model dimensions, step counts and BPB. Use an empty output directory. To restart, repeat the same command with `--resume`. The trainer restores `resume.pt` with model, sampler and optimiser states and verifies the data hashes and schedule. It checks the planned step count because the 6% warm-up and cosine decay depend on it. CUDA kernels can introduce run-to-run numerical variation.

With `--nvml`, the trainer reads cumulative device energy by CUDA UUID at synchronised interval boundaries. It reports average watts, joules per token, tokens per joule and cumulative training Wh for the current process. The first interval includes compilation. Time and energy exclude validation and checkpoint writes. Measurements include other activity on that card. Omit `--nvml` on workers without this counter.

The final `model.safetensors` contains the exact FP32 master state. Keep it alongside `config.json`. The Hugging Face safetensors metadata binds the configuration hash to the tensors. These custom byte models use the local loader below. Keep the separate optimiser checkpoint private. No upload runs during training.

```python
import torch
from honex.export import load_pretrained

model, config = load_pretrained("runs/hone-150m")
with torch.inference_mode():
    logits = model(torch.tensor([list(b"To be")]))
    next_byte = logits[0, -1].argmax().item()
```

To create the packed inference checkpoint, run `python -m honex.packed runs/hone-150m runs/hone-150m.bin`.

## Decode one byte at a time

`Stream` freezes the projected weights and the contribution of each byte at each slot once. Give each request a fresh state and pass the returned state into the next call. This example processes a prompt, then chooses the highest-scoring next byte on the GPU.

```python
import torch
from honex.export import load_pretrained
from honex.stream import Stream

model, _ = load_pretrained("runs/hone-150m", device="cuda")
decoder = Stream(model)
del model
step = torch.compile(decoder, fullgraph=True)
state = decoder.initial_state(batch=1)
with torch.inference_mode():
    for token in torch.tensor(list(b"To be"), device="cuda").split(1):
        logits, state = step(token, state)
    next_byte = logits.argmax(-1)
```

Use `device="cpu"` on both calls and `step = decoder` for eager CPU execution. HX04 carries 24 uint8 entries per request using the [C layout](honex.md#packed-c11-decoding). HX03 retains the original PyTorch interface with 28 int16 entries and empty marker 256. The returned state is a fresh tensor, so two continuations can share one prefix. Discard old states to keep memory constant. Start each document with a fresh state to clear the retained header.

The frozen PyTorch decoder stores integer grid values in FP32 buffers plus a shared `28 × 257 × d` FP32 table. Account for these separately from the packed file. Use FP32 outside autocast when comparing logits. The snapshot stays fixed if the original model is trained further.

## Generate a completion

The CLI accepts either an export directory or a packed Hone-X checkpoint. Feed a nonempty binary prompt on stdin. Stdout contains exactly the requested number of new bytes and can include NULs or invalid UTF-8. Use `printf` to avoid an extra prompt newline.

```bash
printf 'To be' | python -m honex.generate runs/cpu --tokens 64 > completion.bytes
printf 'To be' | python -m honex.generate runs/hone-150m.bin \
  --device cuda --compile --tokens 512 --temperature 0.8 --seed 17 > sample.bytes
```

Temperature zero (the default) selects the largest logit. A positive temperature samples from the whole vocabulary with a device-local generator. To reuse a seed, keep the device and software environment fixed. The decoder updates only the slots while reading the prompt in 4,096-byte chunks and starts scoring at the last prompt byte. Output is buffered in groups of up to 128 bytes. Compilation adds startup time.
