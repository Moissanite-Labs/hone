"""Optional CPU route with ordered accumulation for reproducing the study."""

import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _native():
    lib = ctypes.CDLL(str(Path("build/mix.so").resolve()))
    for f, n, m in [(lib.mix, 4, 5), (lib.grad, 2, 6)]:
        f.argtypes = [ctypes.c_int] * n + [ctypes.c_void_p] * m
        f.restype = None
    return lib


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ids, e, gate, stationary):
        batch, length = ids.shape
        d = e.shape[1]
        if (
            ids.dtype != torch.long
            or ids.device.type != "cpu"
            or e.shape != (256, d)
            or gate.shape != (28, 6, d)
            or not all(
                t.dtype == torch.float32 and t.device.type == "cpu" for t in (e, gate)
            )
            or not 0 < batch * length * d < 2**30
            or not 0 < d < 2**22
            or ids.min() < 0
            or ids.max() > 255
        ):
            raise ValueError("invalid CPU mixer inputs")
        ids, e, gate = ids.contiguous(), e.contiguous(), gate.contiguous()
        saved = torch.empty(batch, length, 56, dtype=torch.uint8, device="cpu")
        out = e.new_zeros(2, batch, length, d)
        _native().mix(
            batch * length,
            length,
            d,
            stationary,
            *(t.data_ptr() for t in (ids, e, gate, out, saved)),
        )
        ctx.save_for_backward(e, gate, saved)
        return out

    @staticmethod
    def backward(ctx, dout):
        e, gate, saved = ctx.saved_tensors
        de, dg = torch.zeros_like(e), torch.zeros_like(gate)
        dout = dout.contiguous()
        _native().grad(
            saved.shape[0] * saved.shape[1],
            e.shape[1],
            *(t.data_ptr() for t in (e, gate, dout, de, dg, saved)),
        )
        return None, de, dg, None


def mix(ids, e, gate, stationary=True):
    return _Mix.apply(ids, e, gate, stationary)
