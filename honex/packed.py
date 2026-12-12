"""Versioned, little-endian, independently loadable integer checkpoint."""

import argparse
import struct
from pathlib import Path

import numpy as np
import torch

from .model import HoneX, _FourLevels, gains, integer

HEADER = struct.Struct("<4sHHHHHH")
MAGIC = b"HX03"
PERSISTENT = b"HX04"


def packed_size(d, width, depth):
    if not (
        0 < d <= 4096
        and 0 < width <= 32768
        and 2 <= depth <= 64
        and d % 24 == width % 4 == 0
    ):
        raise ValueError("unsupported packed dimensions")
    return HEADER.size + 680 * d + depth * (d + d * d // 12 + d * width // 2)


def _bits(codes):
    q = codes.to(torch.uint8).cpu().numpy().reshape(-1, 4)
    return (q[:, 0] | (q[:, 1] << 2) | (q[:, 2] << 4) | (q[:, 3] << 6)).tobytes()


@torch.no_grad()
def pack(model):
    if not isinstance(model, HoneX):
        raise TypeError("expected a Hone-X v3 checkpoint")
    d, width, depth = model.d, model.width, model.depth
    size = packed_size(d, width, depth)
    up, down = gains(d, width, depth)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("non-finite weights")
    magic = PERSISTENT if model.persistent else MAGIC
    buf = bytearray(HEADER.pack(magic, d, width, depth, up, down, 0))

    def i8(x, scale):
        buf.extend(integer(x * scale).to(torch.int8).cpu().numpy().tobytes())

    i8(model.e, 32)
    i8(model.gate, 128)
    for layer in model.layers:
        i8(layer.br, 32)
        buf.extend(_bits(integer(layer.r * 8, 1) + 1))
        for linear, gain in ((layer.up, up), (layer.down, down)):
            q = _FourLevels.apply(linear.weight, gain)
            buf.extend(_bits((q / gain + 3) / 2))
    i8(model.out.weight, 128)
    if len(buf) != size:
        raise ValueError("wrong parameter layout")
    return bytes(buf)


@torch.no_grad()
def unpack(data):
    """Recover grid representatives, preserving inference, discarding optimiser state."""
    if len(data) < HEADER.size:
        raise ValueError("short header")
    magic, d, width, depth, up, down, reserved = HEADER.unpack_from(data)
    if (
        magic not in (MAGIC, PERSISTENT)
        or reserved
        or len(data) != packed_size(d, width, depth)
        or (up, down) != gains(d, width, depth)
    ):
        raise ValueError("invalid checkpoint")
    model = HoneX(d, width, depth, persistent=magic == PERSISTENT)
    pos = HEADER.size

    def read(p, scale, kind=8):
        nonlocal pos
        n = p.numel()
        if kind == 8:
            x = np.frombuffer(data, np.int8, n, pos)
            pos += n
            if x.min() < -127:
                raise ValueError("invalid signed weight")
        else:
            b = np.frombuffer(data, np.uint8, n // 4, pos)
            pos += n // 4
            q = ((b[:, None] >> np.arange(0, 8, 2)) & 3).ravel()
            if kind == 3 and q.max() > 2:
                raise ValueError("invalid ternary weight")
            x = q - 1 if kind == 3 else 2 * q - 3
        p.copy_(torch.from_numpy(x.astype(np.float32)).reshape_as(p) / scale)

    read(model.e, 32)
    read(model.gate, 128)
    for layer in model.layers:
        read(layer.br, 32)
        read(layer.r, 8, 3)
        read(layer.up.weight, 128 / up, 4)
        read(layer.down.weight, 128 / down, 4)
    read(model.out.weight, 128)
    return model.eval()


def main():
    from .export import load_pretrained

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, _ = load_pretrained(args.directory)
    if not isinstance(model, HoneX):
        parser.error("expected a Hone-X checkpoint")
    data = pack(model)
    args.output.write_bytes(data)
    print(f"{len(data)} bytes")


if __name__ == "__main__":
    main()
