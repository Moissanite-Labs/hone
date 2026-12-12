"""Differential tests across the parallel scan, CPU adjoint and packed C decoder."""

import subprocess

import numpy as np
import pytest
import torch

from honex import cpu
from honex.model import HoneX, _FourLevels, integer
from honex.packed import HEADER, pack, unpack
from honex.routing import mix
from studies.controls.rope import FORMATS
from studies.iso import SIZES, _layout, compact, expand


def test_router_gradient_and_causality():
    torch.manual_seed(17)
    ids = torch.randint(0, 256, (3, 101))
    ids[0] = 0
    e = torch.randint(-32, 32, (256, 24)).float().requires_grad_()
    gate = torch.randint(-32, 32, (28, 6, 24)).float().requires_grad_()
    y = torch.stack(mix(ids, e, gate))
    g = torch.randint(-8, 8, y.shape).float()
    ref = cpu.mix(ids, e, gate)
    torch.testing.assert_close(y, ref, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(y, (e, gate), g),
        torch.autograd.grad(ref, (e, gate), g),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        torch.stack(mix(ids[:, :11], e, gate)), y[:, :, :11], atol=0, rtol=0
    )
    for invalid in (-1, 256):
        with pytest.raises(ValueError):
            cpu.mix(torch.tensor([[invalid]]), e, gate)


def test_integer_grid():
    x = torch.tensor([-1000.0, -8.0, -1.0, 0.0, 7.0, 8.0, 1000.0], requires_grad=True)
    y = _FourLevels.apply(x / 128, 4)
    torch.testing.assert_close(
        y, torch.tensor([-12.0, -4.0, -4.0, 4.0, 4.0, 12.0, 12.0])
    )
    y.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    torch.testing.assert_close(
        integer(torch.tensor([-1.5, -0.5, 0.5, 127.5])),
        torch.tensor([-1.0, 0.0, 1.0, 127.0]),
    )


@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize(
    "d,width,depth,size",
    [
        (24, 28, 3, None),
        (120, 460, 2, 139456),
        (192, 1444, 2, 414352),
        (384, 64, 4, None),
    ],
)
def test_decode(tmp_path, d, width, depth, size, persistent):
    torch.manual_seed(103)
    model = HoneX(d, width, depth, persistent=persistent)
    raw = pack(model)
    np.testing.assert_equal(raw[:4], b"HX04" if persistent else b"HX03")
    if size:
        np.testing.assert_equal(len(raw), size)
    restored = unpack(raw)
    np.testing.assert_equal(pack(restored) == raw, True)
    path = tmp_path / "model.hx"
    path.write_bytes(raw)
    x = torch.cat((torch.arange(256), torch.randint(0, 256, (257,))))
    with torch.inference_mode():
        expected = model(x.view(1, -1))[0]
        torch.testing.assert_close(restored(x.view(1, -1))[0], expected, rtol=0, atol=0)
    buf = subprocess.check_output(["build/decode", path], input=bytes(x.tolist()))
    out = np.frombuffer(buf, np.float32).reshape(len(x), 256)
    np.testing.assert_array_equal(out, expected.numpy())


def test_bad_checkpoint(tmp_path):
    torch.manual_seed(61)
    model = HoneX(24, 12)
    raw = pack(model)
    path = tmp_path / "bad.hx"
    broken = [b"", raw[:-1], raw + b"0"]
    for where, value in [
        (0, 0),
        (4, 23),
        (6, 3),
        (8, 1),
        (10, 0),
        (14, 1),
        (HEADER.size, 128),
        (HEADER.size + 425 * 24, 3),
        (len(raw) - 1, 128),
    ]:
        broken.append(raw[:where] + bytes([value]) + raw[where + 1 :])
    for data in broken:
        with pytest.raises(ValueError):
            unpack(data)
        path.write_bytes(data)
        result = subprocess.run(
            ["build/decode", path], input=b"abc", capture_output=True, check=False
        )
        np.testing.assert_equal(result.returncode != 0, True)
    with torch.no_grad():
        model.gate[0, 0, 0] = float("inf")
    with pytest.raises(ValueError):
        pack(model)


@pytest.mark.parametrize("fmt", FORMATS)
def test_exact_byte_match(fmt):
    rng = np.random.default_rng(17)
    u = rng.integers(0, 256, size=FORMATS[fmt].nbytes, dtype="u1")
    positions = _layout(fmt)
    u[positions] &= 127
    raw = compact(u.tobytes(), fmt)
    np.testing.assert_equal(len(raw), SIZES[fmt[:-1]])
    np.testing.assert_equal(expand(raw, fmt) == u.tobytes(), True)
    u[positions[0]] |= 128
    with pytest.raises(ValueError):
        compact(u.tobytes(), fmt)
