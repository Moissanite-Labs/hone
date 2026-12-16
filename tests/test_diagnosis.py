"""Exercise the v2 interventions without trained weights or a private corpus."""

from pathlib import Path

import numpy as np
import pytest

from studies.diagnosis.codec import NORMS, PATTERNS, lattice, quantize
from studies.diagnosis.trace_v2 import calibration, mix, refit


def test_lattice_invariants():
    groups = np.random.default_rng(42).normal(size=(5, 120))
    q, scales = lattice(groups, np.ones_like(groups), half=True)
    words = q.reshape(-1, 8)
    np.testing.assert_equal(np.all(words.sum(1) % 4 == 0), True)
    np.testing.assert_equal(np.all(words % 2 == words[:, :1] % 2), True)
    np.testing.assert_equal(np.all(np.isin((words**2).sum(1), NORMS)), True)
    np.testing.assert_array_equal(scales, scales.astype(np.float16))
    for row in np.sort(abs(words), axis=1)[:, ::-1]:
        np.testing.assert_equal(np.any(np.all(row == PATTERNS, axis=1)), True)


@pytest.mark.parametrize("method", ["int2", "e8", "row"])
def test_group_cuts(method):
    rng = np.random.default_rng(1)
    w = rng.standard_normal((17, 120)).astype(np.float32)
    x = rng.integers(-127, 128, (3, 120)).astype(np.float32)
    op = quantize(w, method)
    np.testing.assert_allclose(op(x), x @ op.weight.T, rtol=2e-5, atol=3e-4)


def test_per_row_scale_isolates_small_rows():
    w = np.ones((8, 120), dtype=np.float32)
    w[1:] *= 32
    np.testing.assert_equal(np.count_nonzero(quantize(w).weight[0]), 0)
    row = quantize(w, "row").weight
    np.testing.assert_array_equal(row[0], quantize(w[:1], "row").weight[0])
    np.testing.assert_equal(np.all(row[0] != 0), True)


def test_ridge_normal_equations():
    rng = np.random.default_rng(110)
    x, z = rng.normal(size=(2, 8, 12))
    w = rng.normal(size=(4, 12))
    q = refit(w, x, z)
    lam = 0.15 * (z**2).mean()
    grad = (q @ z.T - w @ x.T) @ z / len(z) + lam * (q - w)
    np.testing.assert_allclose(grad, 0, atol=1e-12)


def test_causal_bank():
    rng = np.random.default_rng(66)
    p = {"embedding": rng.normal(size=(256, 120)), "gate": rng.normal(size=(168, 120))}
    ids = rng.integers(0, 256, size=(1, 31))
    for layer in (0, 1):
        full = mix(ids, layer, p)
        for n in (1, 11):
            np.testing.assert_array_equal(full[:n], mix(ids[:, :n], layer, p))


def test_calibration_breaks_at_source_boundaries(monkeypatch):
    data = np.repeat([7, 9], 4285)
    offsets = np.arange(4285 - 128)

    def arrays(task, split):
        np.testing.assert_equal((task, split), ("code", "train"))
        return data, np.concatenate((offsets, offsets + 4285))

    monkeypatch.setattr("studies.diagnosis.trace_v2.arrays", arrays)
    sample, _ = calibration("code")
    np.testing.assert_equal(sample.shape, (64, 129))
    np.testing.assert_equal(np.all(sample == sample[:, :1]), True)


@pytest.mark.skipif(
    not Path("build/mix.so").is_file(), reason="build the CPU mixer first"
)
def test_dynamic_v2_matches_parallel_replay():
    import torch

    from honex.packed import pack
    from studies.diagnosis.fit_v2 import DynamicV2
    from studies.diagnosis.trace_v2 import hidden, load_weights, rounded

    torch.manual_seed(75)
    model = DynamicV2(d=120, width=688)
    with pytest.raises(TypeError):
        pack(model)
    ids = torch.randint(256, (2, 31))
    logits = model(ids)
    logits.square().mean().backward()
    for param in model.parameters():
        np.testing.assert_equal(torch.isfinite(param.grad).all().item(), True)
    data = b"".join(
        p.detach().numpy().astype("<f4").tobytes() for p in model.parameters()
    )
    w = load_weights(data)
    p = {k: rounded(v, 1 if k.startswith("transition") else 127) for k, v in w.items()}
    proj = {k: quantize(v, "base") for k, v in p.items()}
    state = hidden([mix(ids.numpy(), j, p) for j in (0, 1)], p, proj)
    pred = proj["out"](state).reshape(*ids.shape, -1) / 4096
    np.testing.assert_array_equal(logits.detach().numpy(), pred)
