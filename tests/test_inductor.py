"""Compile both byte banks and backpropagate through the straight-through estimators."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from honex.model import HoneX
from honex.routing import addresses
from honex.train import _loss

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _banks(ids):
    return addresses(ids, 0), addresses(ids, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_inductor_addresses(device, dynamic):
    # CPU normally bypasses the pointwise cat that exposed the H200 failure.
    compiled = torch.compile(
        _banks,
        backend="inductor",
        fullgraph=True,
        dynamic=dynamic,
        options={"force_pointwise_cat": True},
    )
    lengths = (0, 1, 6, 7, 8, 4096) if dynamic else (128,)
    for length in lengths:
        t = torch.arange(length, device=device)
        ids = torch.stack((t % 256, torch.full_like(t, 255)))
        actual = compiled(ids)
        torch.testing.assert_close(actual, _banks(ids), atol=0, rtol=0)

        # Check both banks against the original seven-slot rule independently.
        recent = (t[:, None] - torch.arange(7, device=device)).clamp_min(-1)
        for bank in actual:
            torch.testing.assert_close(
                bank[..., :7], recent.expand_as(bank[..., :7]), atol=0, rtol=0
            )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32", "bf16"])
def test_inductor_training_step(device, dynamic, bf16):
    if device == "cuda" and bf16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    torch.manual_seed(17)
    model = HoneX(24, 48).to(device)
    compiled = torch.compile(model, backend="inductor", fullgraph=True, dynamic=dynamic)

    def step(net, batch):
        model.zero_grad(set_to_none=True)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
            # Keep the strided prefix and next-byte targets used by the trainer.
            logits = net(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        loss.backward()
        grads = {name: p.grad for name, p in model.named_parameters()}
        np.testing.assert_equal([name for name, g in grads.items() if g is None], [])
        return logits.detach(), grads

    lengths = (17, 33) if dynamic else (128,)
    for length in lengths:
        batch = torch.randint(256, (2, length + 1))
        batch[0, :6] = torch.tensor([255, 0, 32, 255, 0, 0])
        batch = batch.to(device)
        expected, eager_grads = step(model, batch)
        actual, grads = step(compiled, batch)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        torch.testing.assert_close(grads, eager_grads, atol=1e-6, rtol=1e-5)


def test_training_graph_has_no_breaks():
    torch.manual_seed(17)
    report = torch._dynamo.explain(_loss)(HoneX(24, 48), torch.randint(256, (2, 18)))
    np.testing.assert_equal(
        (report.graph_count, report.graph_break_count),
        (1, 0),
        str(report.break_reasons),
    )
