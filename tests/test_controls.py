"""Independent checks of the packed baselines and the shared byte splits."""

import itertools
import json

import numpy as np
import pytest
import torch

from honex.rope import Rope
from studies.controls.rope import FORMATS, _fit, _int2, pack, unpack
from studies.corpus import T, arrays, blocks, sha


@pytest.mark.parametrize("fmt", FORMATS)
def test_format(fmt):
    torch.manual_seed(7)
    spec = FORMATS[fmt]
    model = Rope(spec.d, spec.width)
    with torch.no_grad():
        # Both the vocabulary and the partial final group in the wide MLP.
        for p in (model.emb.weight, model.blocks[0].down.weight):
            p[0].zero_()
            p[1, -4:] = torch.tensor([-3, -1, 1, 3]) / 8
            p[1, :-4] = 1 / 8
    blob = pack(model, fmt)
    np.testing.assert_equal(len(blob), spec.nbytes)
    decoded = unpack(blob, fmt)
    for x in (decoded.emb.weight, decoded.blocks[0].down.weight):
        np.testing.assert_equal(x[0].count_nonzero().item(), 0)
        atol = 0 if spec.bits == 2 else 0.002
        torch.testing.assert_close(
            x[1, -4:], torch.tensor([-3, -1, 1, 3]) / 8, atol=atol, rtol=0
        )
    for bad in (blob[:-1], blob + b"\x00"):
        with pytest.raises(ValueError):
            unpack(bad, fmt)


def test_int2_optimality_and_zero_gram():
    x = np.array([[0.0, -0.08, 0.15, 0.025], [0.25, 0.117, -0.16, -0.01]])
    codes, scales = _fit(x)
    q = np.array(list(itertools.product((-3, -1, 1, 3), repeat=4)))
    for i, row in enumerate(x):
        candidates = np.maximum(q @ row / (q**2).sum(axis=1), 0)
        stored = candidates.astype(np.float16).astype(float)
        best = ((stored[:, None] * q - row) ** 2).sum(axis=1).min()
        approx = (2 * codes[i].astype(float) - 3) * scales[i]
        np.testing.assert_allclose(((approx - row) ** 2).sum(), best)
    packed, scale = _int2(x, 4, np.zeros((4, 4)))
    reference, expected = _int2(x, 4)
    np.testing.assert_equal(packed, reference)
    np.testing.assert_array_equal(scale, expected)


def test_disjoint_code_windows(tmp_path, monkeypatch):
    monkeypatch.setenv("HONE_DATA", str(tmp_path))
    files = [bytes([i]) * n for i, n in enumerate((T, T + 1, 2 * T + 1))]
    raw = b"".join(files)
    (tmp_path / "code-test").write_bytes(raw)
    meta = {
        "files": [{"size": len(f), "split": "test", "sha256": sha(f)} for f in files],
        "code-test": {"sha256": sha(raw)},
    }
    manifest = tmp_path / "splits.json"
    manifest.write_text(json.dumps(meta))
    np.testing.assert_array_equal(arrays("code", "test")[1], [T, 2 * T + 1, 3 * T + 1])
    for row, value in zip(blocks("code", "test"), (1, 2, 2), strict=True):
        np.testing.assert_array_equal(row, value)
    meta["files"][1]["size"] -= 1
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        arrays("code", "test")


def test_find_code_by_digest(tmp_path):
    from studies.prepare import code_files

    payload = b"a" * (T + 1)
    (tmp_path / "renamed.py").write_bytes(payload)
    (tmp_path / "different.c").write_bytes(b"z" * (T + 1))
    record = {"sha256": sha(payload), "size": len(payload)}
    recovered = code_files([tmp_path], [record])
    np.testing.assert_equal(recovered[sha(payload)], payload)
    with pytest.raises(ValueError, match="duplicate"):
        code_files([tmp_path], [record, record])
    with pytest.raises(ValueError, match="missing"):
        code_files([tmp_path], [{**record, "sha256": sha(b"missing")}])


def test_calibration_removes_hooks():
    from studies.controls.rope import calibrate

    torch.manual_seed(23)
    model = Rope(64, 258)
    inputs = torch.arange(16).view(2, 8)
    gram = calibrate(model, inputs)
    np.testing.assert_equal(len(gram), 9)
    np.testing.assert_equal(gram["out.weight"].shape, (64, 64))
    np.testing.assert_allclose(gram["out.weight"], gram["out.weight"].T)
    before = gram["out.weight"].copy()
    model(inputs)
    np.testing.assert_array_equal(before, gram["out.weight"])
    with pytest.raises(ValueError, match="nonempty"):
        calibrate(model, inputs[:0])
    with pytest.raises(ValueError, match="model does not match"):
        pack(Rope(64, 258, heads=8), "small8")
