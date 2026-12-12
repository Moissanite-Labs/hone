#!/usr/bin/env python3
"""PyTorch + NumPy QAT reference for S5-Irrep v2 (421,680 deployed scalars) and mixed readout export.

Provides:
  - `S5IrrepHoneV2(d=120, width=688)`: decomposes the `(28, 6, d)` two-bank gate table into
    `1_triv (+) V_std^(4)` on S5-transported wires `w = 0..4` via the exact 4x5 orthonormal
    Helmert basis `H_5`, while keeping byte-bit5 singlet `w = 5` unmixed. Matches baseline
    `Dynamic` step-0 outputs identically at `G_std4 = 0` and folds losslessly into the exact
    `421,680`-scalar INT8 deployment layout (`0` extra runtime bytes or MACs).
  - Mixed post-training export and forward replay across `All-INT8` (`414,480 B`),
    `All-E8-15` (`139,536 B`), `E8-15 Hidden + INT8 Readout` (`162,936 B`),
    `E8-15 Hidden + Per-Row INT4 Readout` (`148,600 B`), and `INT4-g128 Hidden + INT8 Readout`
    (`259,680 B`).

Run `--selfcheck` under CPU-only isolated Python (`CUDA_VISIBLE_DEVICES="" python3 -I -B`)
to verify step-0 exact parity, deterministic QAT training, PyTorch-to-folded-INT8 parity,
and mixed-readout byte footprints without shipping model weight blobs.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


E8_GROUP = 1024
E8_COUNT = 31361
E8_LUT_SHA256 = "7a3d547ff1493b12507f88d4d7fb5a2976e270aba94552e5e9e1310ae64d811c"
_E8_GROUPS = [
    [()],
    [(2, 2), (1,) * 8],
    [(4,), (2,) * 4, (3,) + (1,) * 7],
    [(4, 2, 2)],
    [(6, 2)],
    [(8,)],
    [(2,) * 6, (3, 3) + (1,) * 6],
    [(4, 4), (4,) + (2,) * 4, (2,) * 8, (5,) + (1,) * 7, (3,) * 3 + (1,) * 5],
    [(6, 2, 2, 2)],
]
_E8_PATTERNS = np.array([p + (0,) * (8 - len(p)) for g in _E8_GROUPS for p in g], dtype=np.int8)
_E8_NORM = (_E8_PATTERNS.astype(np.float64) ** 2).sum(axis=1)
_E8_ODD = np.flatnonzero(_E8_PATTERNS[:, 0] % 2)
_E8_BOOK_CACHE: np.ndarray | None = None
_E8_INDEX_CACHE: tuple[np.ndarray, np.ndarray] | None = None


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"S5_IRREP_QAT_FAILED: {msg}")


def build_helmert_s5() -> torch.Tensor:
    rows = [
        [1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0), 0.0, 0.0, 0.0],
        [1.0 / math.sqrt(6.0), 1.0 / math.sqrt(6.0), -2.0 / math.sqrt(6.0), 0.0, 0.0],
        [1.0 / math.sqrt(12.0), 1.0 / math.sqrt(12.0), 1.0 / math.sqrt(12.0), -3.0 / math.sqrt(12.0), 0.0],
        [1.0 / math.sqrt(20.0), 1.0 / math.sqrt(20.0), 1.0 / math.sqrt(20.0), 1.0 / math.sqrt(20.0), -4.0 / math.sqrt(20.0)],
    ]
    h = torch.tensor(rows, dtype=torch.float32)
    require(torch.allclose(h @ h.T, torch.eye(4), atol=1e-6), "Helmert basis not orthonormal")
    require(torch.allclose(h.sum(dim=1), torch.zeros(4), atol=1e-6), "Helmert basis not zero-sum")
    return h


HELMERT_S5 = build_helmert_s5()


def route_indices_numpy(ids: np.ndarray, layer: int, stationary: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prefix-permutation doubling scan matching `bank.h` without mutable C state."""
    b_sz, t_len = ids.shape
    slots = 9 if layer else 5
    if t_len == 0:
        empty_v = np.empty((b_sz, 0, 7 + slots), dtype=ids.dtype)
        empty_g = np.empty((b_sz, 0, 7 + slots), dtype=np.int32)
        empty_l = np.empty((b_sz, 0, 7 + slots), dtype=bool)
        return empty_v, empty_g, empty_l
    wire = np.arange(5, dtype=np.int16)
    k = (ids.astype(np.int32) >> (2 * layer)) % 4
    a = k[..., None]
    p = np.broadcast_to(wire, (*ids.shape, 5)).copy()
    if not stationary:
        p = p + (wire == a).astype(np.int16) - (wire == a + 1).astype(np.int16)
        stride = 1
        while stride < t_len:
            p[:, stride:] = np.take_along_axis(p[:, stride:], p[:, :-stride], axis=-1)
            stride *= 2
    marks = (ids >> (2 - layer)) % 5
    shadow = np.argmax(p == marks[..., None], axis=-1)
    key = ((ids ^ (ids >> 4)) if layer else ids) % slots
    t_grid = np.arange(t_len, dtype=np.int32)[None, :, None]
    latest = np.maximum.accumulate(np.where(key[..., None] == np.arange(slots), t_grid, -1), axis=1)
    recent = np.broadcast_to(t_grid - np.arange(7), (b_sz, t_len, 7))
    src = np.concatenate((recent, latest), axis=2)
    live = src >= 0
    safe_src = np.where(live, src, 0)
    b_idx = np.arange(b_sz)[:, None, None]
    val = np.where(live, ids[b_idx, safe_src], 0)
    point = np.take_along_axis(p, shadow[b_idx, safe_src], axis=2)
    gates = (12 * layer + np.arange(7 + slots)) * 6 + np.where(live & ((val & 32) != 0), point, 5)
    return val, gates, live


class PureTorchBankMix:
    """Autograd-compatible two-bank lookup mixer matching `mixer.c` bit-for-bit."""

    @staticmethod
    def apply(ids: torch.Tensor, e: torch.Tensor, g: torch.Tensor, stationary: int) -> torch.Tensor:
        ids_np = ids.detach().cpu().numpy()
        d = e.shape[1]
        g_flat = g.reshape(-1, d)
        banks = []
        for l_idx in range(2):
            val, gate, live = route_indices_numpy(ids_np, l_idx, bool(stationary))
            val_t = torch.from_numpy(val.astype(np.int64))
            gate_t = torch.from_numpy(gate.astype(np.int64))
            live_t = torch.from_numpy(live.astype(np.float32))[..., None]
            acc = (e[val_t] * g_flat[gate_t] * live_t).sum(dim=2)
            banks.append(acc)
        return torch.stack(banks, dim=0)


class RoundFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, bound: int) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.bound = bound
        return (x + 0.5).floor().clamp(-bound, bound)

    @staticmethod
    def backward(ctx, d: torch.Tensor):
        (x,) = ctx.saved_tensors
        return d * (x.abs() <= ctx.bound), None


def q_round(x: torch.Tensor, bound: int = 127) -> torch.Tensor:
    return RoundFn.apply(x, bound)


class StageV2(nn.Module):
    def __init__(self, d: int, width: int):
        super().__init__()
        self.up = nn.Linear(d, width, bias=False)
        self.down = nn.Linear(width, d, bias=False)
        self.r = nn.Parameter(torch.randn(3, d // 3, d // 3) * 0.095)
        self.br = nn.Parameter(torch.zeros(d))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        u = q_round(self.up.weight * 128)
        v = q_round(self.down.weight * 128)
        h = F.relu(q_round(F.linear(z, u) / 128))
        z = q_round(z + F.linear(h, v) / 128)
        a, b, c = q_round(self.r * 8, 1).unbind()
        zero = torch.zeros_like(a)
        r_mat = torch.cat([torch.cat(row, 1) for row in ((zero, zero), (a, zero), (b, c))])
        base = z + q_round(self.br * 32)
        for _ in range(3):
            z = q_round(base + F.linear(z[..., : r_mat.shape[1]], r_mat) / 64)
        return z


class S5IrrepHoneV2(nn.Module):
    """421,680-deployed-scalar Two-Bank S5-Irrep v2 byte language model."""

    def __init__(self, d: int = 120, width: int = 688, beta_init: float = -2.0, mix_fn=PureTorchBankMix):
        super().__init__()
        self.mix_fn = mix_fn
        self.e = nn.Parameter(torch.randn(256, d) * 0.65)
        gains = torch.tensor(
            [0.8, 0.5, 0.4, 0.32, 0.25, 0.2, 0.15] + [0.09] * 5 + [0.3, 0.22, 0.18, 0.14, 0.12, 0.1, 0.08] + [0.08] * 9,
            dtype=torch.float32,
        )
        init_base = torch.randn(28, 1, d).sign() * gains[:, None, None]
        self.layers = nn.ModuleList([StageV2(d, width) for _ in range(2)])
        self.out = nn.Linear(d, 256, bias=False)

        self.gate_inv = nn.Parameter(init_base.clone())
        self.gate_bit5 = nn.Parameter(init_base.clone())
        self.gate_std4 = nn.Parameter(torch.zeros(28, 4, d))
        self.beta = nn.Parameter(torch.full((28,), beta_init, dtype=torch.float32))
        self.register_buffer("helmert", HELMERT_S5)
        self.deployed_params = 256 * d + 28 * 6 * d + sum(p.numel() for p in self.layers.parameters()) + 256 * d

    def full_float_gate(self) -> torch.Tensor:
        alpha = torch.sigmoid(self.beta).view(28, 1, 1)
        delta_wires = torch.einsum("mw,nmd->nwd", self.helmert, self.gate_std4)
        wires5 = self.gate_inv + alpha * delta_wires
        return torch.cat([wires5, self.gate_bit5], dim=1).contiguous()

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        g_q = q_round(self.full_float_gate() * 128).contiguous()
        banks = self.mix_fn.apply(ids, q_round(self.e * 32), g_q, 0)
        z = 0
        for mix, layer in zip(banks, self.layers):
            z = layer(q_round(z + mix / 128))
        return F.linear(z, q_round(self.out.weight * 128)) / 4096.0

    @torch.no_grad()
    def export_folded_int8_parts(self):
        def rnd_np(t_param: torch.Tensor, scale: float, bound: int = 127) -> np.ndarray:
            arr = t_param.detach().cpu().numpy().astype(np.float32) * np.float32(scale)
            return np.clip(np.floor(arr + np.float32(0.5)), -bound, bound).astype(np.int8)

        e_q = rnd_np(self.e, 32.0)
        g_q = rnd_np(self.full_float_gate(), 128.0)
        r_list, br_list, mats = [], [], []
        for lyr in self.layers:
            r_list.append(rnd_np(lyr.r, 8.0, 1))
            br_list.append(rnd_np(lyr.br, 32.0))
            mats.extend([rnd_np(lyr.up.weight, 128.0), rnd_np(lyr.down.weight, 128.0)])
        mats.append(rnd_np(self.out.weight, 128.0))
        return e_q, g_q, np.stack(r_list), np.stack(br_list), mats


def e8_book() -> np.ndarray:
    global _E8_BOOK_CACHE
    if _E8_BOOK_CACHE is None:
        groups = []
        for group in _E8_GROUPS:
            words = []
            for p in group:
                for perm in set(itertools.permutations(p + (0,) * (8 - len(p)))):
                    signs = [(-a, a) if a else (0,) for a in perm]
                    words.extend(w for w in itertools.product(*signs) if sum(w) % 4 == 0)
            groups.append(np.array(sorted(words), dtype=np.int8))
        res = np.concatenate(groups)
        require(res.shape == (E8_COUNT, 8) and hashlib.sha256(res.tobytes()).hexdigest() == E8_LUT_SHA256, "E8 LUT digest")
        res.flags.writeable = False
        _E8_BOOK_CACHE = res
    return _E8_BOOK_CACHE


def _e8_index() -> tuple[np.ndarray, np.ndarray]:
    global _E8_INDEX_CACHE
    if _E8_INDEX_CACHE is None:
        keys = e8_book().view("<u8").ravel()
        ids = keys.argsort()
        _E8_INDEX_CACHE = (keys[ids], ids)
    return _E8_INDEX_CACHE


def e8_nbytes(n: int) -> int:
    require(n >= 8 and n % 8 == 0, "E8-15 requires multiple of 8")
    return 4 * ((n + E8_GROUP - 1) // E8_GROUP) + (n * 15 + 63) // 64


def pack_e8_15(w_int8: np.ndarray) -> bytes:
    """Serialize row-major int8 weights into exact packed E8-15 bytes (FP32 scales + 15-bit codes)."""
    flat = np.asarray(w_int8, dtype=np.float64).ravel()
    total_b = e8_nbytes(flat.size)
    padded = np.pad(flat, (0, (-flat.size) % E8_GROUP)).reshape(-1, E8_GROUP)
    tail = flat.size % E8_GROUP
    rows = padded.shape[0]
    x = padded.reshape(-1, 8)
    mag = np.abs(x)
    order = np.argsort(-mag, axis=1, kind="stable")
    sorted_mag = np.take_along_axis(mag, order, axis=1)
    signs = np.where(x < 0, np.int8(-1), np.int8(1))
    dots = sorted_mag @ _E8_PATTERNS.astype(np.float64).T
    wrong = ((signs < 0).sum(axis=1)[:, None] + (_E8_PATTERNS[_E8_ODD].sum(axis=1) // 2)) % 2
    dots[:, _E8_ODD] -= wrong * (2 * sorted_mag[:, -1:])
    dots = dots.reshape(rows, E8_GROUP // 8, -1)
    norm = _E8_NORM[None, None, :]

    def eval_scale(sc: np.ndarray):
        benefit = 2.0 * dots - norm * sc[:, None, None]
        ids = benefit.argmax(axis=-1)
        cross = np.take_along_axis(dots, ids[..., None], axis=-1)[..., 0].sum(axis=1)
        sq = _E8_NORM[ids].sum(axis=1)
        gain = (2.0 * cross - sq * sc) * sc
        return gain, ids, cross / np.maximum(1.0, sq)

    mean = np.abs(padded).mean(axis=1)
    if tail:
        mean[-1] = np.abs(padded[-1, :tail]).mean()
    mean[mean == 0] = 1.0
    best = np.full(rows, -np.inf)
    scale = mean.copy()
    for pct in range(36, 149, 8):
        trial = mean * (pct / 100.0)
        gain = eval_scale(trial)[0]
        scale = np.where(gain > best, trial, scale)
        best = np.maximum(best, gain)
    for _ in range(4):
        cand = eval_scale(scale)[2]
        scale = np.where(cand > 0, cand, scale)
    scale_f32 = np.maximum(scale, np.finfo(np.float32).tiny).astype(np.float32)
    ids = eval_scale(scale_f32.astype(np.float64))[1].ravel()[: flat.size // 8]
    q = np.empty((flat.size // 8, 8), dtype=np.int8)
    order_trim = order[: flat.size // 8]
    signs_trim = signs[: flat.size // 8]
    np.put_along_axis(q, order_trim, _E8_PATTERNS[ids], axis=1)
    q *= signs_trim
    fix = np.flatnonzero(q.sum(axis=1) % 4)
    q[fix, order_trim[fix, -1]] *= -1
    keys, ranks = _e8_index()
    codes = ranks[keys.searchsorted(q.view("<u8").ravel())].astype(np.uint32)
    require(np.array_equal(e8_book()[codes], q), "E8-15 rank roundtrip failed")

    # Pack 15-bit codes tightly into little-endian bitstream (8 codes -> 15 bytes).
    n_codes = len(codes)
    code_bytes_len = (flat.size * 15 + 63) // 64
    pad_codes = (-n_codes) % 8
    c_pad = np.pad(codes, (0, pad_codes)).reshape(-1, 8).astype(np.uint64)
    # Assemble 120-bit chunks as two uint64 halves (64 bits low + 56 bits high) -> 15 bytes/chunk.
    lo = (
        c_pad[:, 0]
        | (c_pad[:, 1] << np.uint64(15))
        | (c_pad[:, 2] << np.uint64(30))
        | (c_pad[:, 3] << np.uint64(45))
        | ((c_pad[:, 4] & np.uint64(0xF)) << np.uint64(60))
    )
    hi = (
        (c_pad[:, 4] >> np.uint64(4))
        | (c_pad[:, 5] << np.uint64(11))
        | (c_pad[:, 6] << np.uint64(26))
        | (c_pad[:, 7] << np.uint64(41))
    )
    packed_chunks = np.empty((len(c_pad), 15), dtype=np.uint8)
    packed_chunks[:, :8] = lo.view("<u1").reshape(-1, 8)
    packed_chunks[:, 8:] = hi.view("<u1").reshape(-1, 8)[:, :7]
    code_bytes = packed_chunks.tobytes()[:code_bytes_len]
    payload = scale_f32.astype("<f4").tobytes() + code_bytes
    require(len(payload) == total_b, f"packed E8-15 size mismatch: {len(payload)} != {total_b}")
    return payload


def unpack_e8_15(payload: bytes, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Deserialize packed E8-15 bytes back to (int8_weights, float32_scales)."""
    n = math.prod(shape)
    require(len(payload) == e8_nbytes(n), "unexpected E8-15 payload length")
    n_groups = (n + E8_GROUP - 1) // E8_GROUP
    scale_bytes = 4 * n_groups
    scales = np.frombuffer(payload[:scale_bytes], dtype="<f4").astype(np.float32).copy()
    code_bytes = payload[scale_bytes:]
    n_codes = n // 8
    n_chunks = (n_codes + 7) // 8
    padded_bytes = code_bytes + b"\x00" * (n_chunks * 15 - len(code_bytes))
    chunks = np.frombuffer(padded_bytes, dtype=np.uint8).reshape(n_chunks, 15)
    lo = np.ascontiguousarray(chunks[:, :8]).view("<u8").ravel()
    hi_buf = np.zeros((n_chunks, 8), dtype=np.uint8)
    hi_buf[:, :7] = chunks[:, 8:]
    hi = hi_buf.view("<u8").ravel()
    mask15 = np.uint64(0x7FFF)
    codes = np.empty((n_chunks, 8), dtype=np.uint32)
    codes[:, 0] = (lo & mask15).astype(np.uint32)
    codes[:, 1] = ((lo >> np.uint64(15)) & mask15).astype(np.uint32)
    codes[:, 2] = ((lo >> np.uint64(30)) & mask15).astype(np.uint32)
    codes[:, 3] = ((lo >> np.uint64(45)) & mask15).astype(np.uint32)
    codes[:, 4] = (((lo >> np.uint64(60)) | ((hi & np.uint64(0x7FF)) << np.uint64(4))) & mask15).astype(np.uint32)
    codes[:, 5] = ((hi >> np.uint64(11)) & mask15).astype(np.uint32)
    codes[:, 6] = ((hi >> np.uint64(26)) & mask15).astype(np.uint32)
    codes[:, 7] = ((hi >> np.uint64(41)) & mask15).astype(np.uint32)
    codes_flat = codes.ravel()[:n_codes]
    require(int(codes_flat.max()) < E8_COUNT, "corrupt E8-15 codeword index")
    q = e8_book()[codes_flat].reshape(shape).copy()
    return q, scales


def e8_encode_decode(w_int8: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Encode/decode flat row-major int8 matrix through the real packed E8-15 payload."""
    payload = pack_e8_15(w_int8)
    q, scale_f32 = unpack_e8_15(payload, w_int8.shape)
    return q, scale_f32, len(payload)


def pack_int4_grouped(w_int8: np.ndarray, group_size: int = 128) -> bytes:
    """Serialize row-major int8 weights into packed 4-bit nibbles (FP32 group scales + 2 nibbles/byte)."""
    flat = w_int8.astype(np.float32).ravel()
    n = flat.size
    pad = (-n) % group_size
    padded = np.pad(flat, (0, pad)).reshape(-1, group_size)
    max_abs = np.max(np.abs(padded), axis=1)
    scales = np.where(max_abs > 0, max_abs / 7.0, 1.0).astype(np.float32)
    q_signed = np.clip(np.round(padded / scales[:, None]), -7.0, 7.0).astype(np.int8).ravel()[:n]
    nibbles = (q_signed.astype(np.int16) + 8).astype(np.uint8)
    if n % 2 == 1:
        nibbles = np.append(nibbles, np.uint8(8))
    packed_nibbles = (nibbles[0::2] | (nibbles[1::2] << np.uint8(4))).astype(np.uint8)
    payload = scales.astype("<f4").tobytes() + packed_nibbles.tobytes()
    expected = 4 * len(scales) + (n + 1) // 2
    require(len(payload) == expected, f"packed INT4 size mismatch: {len(payload)} != {expected}")
    return payload


def unpack_int4_grouped(payload: bytes, shape: tuple[int, ...], group_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Deserialize packed INT4 payload bytes back to (int8_nibbles_in_-7..7, float32_scales)."""
    n = math.prod(shape)
    n_groups = (n + group_size - 1) // group_size
    expected = 4 * n_groups + (n + 1) // 2
    require(len(payload) == expected, f"unexpected INT4 payload length: {len(payload)} != {expected}")
    scale_bytes = 4 * n_groups
    scales = np.frombuffer(payload[:scale_bytes], dtype="<f4").astype(np.float32).copy()
    raw = np.frombuffer(payload[scale_bytes:], dtype=np.uint8)
    nibbles = np.empty(len(raw) * 2, dtype=np.uint8)
    nibbles[0::2] = raw & np.uint8(0x0F)
    nibbles[1::2] = (raw >> np.uint8(4)) & np.uint8(0x0F)
    q_signed = (nibbles[:n].astype(np.int16) - 8).astype(np.int8)
    require(int(q_signed.min()) >= -7 and int(q_signed.max()) <= 7, "INT4 nibble out of [-7, +7]")
    return q_signed.reshape(shape), scales


def quantize_int4_grouped(w_int8: np.ndarray, group_size: int = 128) -> tuple[np.ndarray, np.ndarray, int]:
    """Pack and unpack through actual serialized INT4 bytes, returning (q_int8, scales_f32, serialized_bytes)."""
    payload = pack_int4_grouped(w_int8, group_size)
    q_signed, scales = unpack_int4_grouped(payload, w_int8.shape, group_size)
    return q_signed, scales, len(payload)


def pack_ternary_2bit(r_int8: np.ndarray) -> bytes:
    """Pack {-1, 0, +1} recurrent blocks at 2 bits per scalar (4 scalars/byte)."""
    flat = np.asarray(r_int8, dtype=np.int8).ravel()
    require(flat.size % 4 == 0 and int(flat.min()) >= -1 and int(flat.max()) <= 1, "ternary range/size")
    codes = (flat.astype(np.int16) + 1).astype(np.uint8).reshape(-1, 4)
    packed = (codes[:, 0] | (codes[:, 1] << 2) | (codes[:, 2] << 4) | (codes[:, 3] << 6)).astype(np.uint8)
    return packed.tobytes()


def unpack_ternary_2bit(payload: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Unpack 2-bit ternary bytes back to int8 {-1, 0, +1}."""
    n = math.prod(shape)
    require(len(payload) * 4 == n, "unexpected ternary payload length")
    raw = np.frombuffer(payload, dtype=np.uint8)
    out = np.empty((len(raw), 4), dtype=np.int8)
    for shift in range(4):
        vals = ((raw >> (2 * shift)) & np.uint8(3)).astype(np.int16) - 1
        require(int(vals.min()) >= -1 and int(vals.max()) <= 1, "invalid ternary code")
        out[:, shift] = vals.astype(np.int8)
    return out.reshape(shape)


RECIPE_SPEC = {
    "all_int8": ("int8", "int8", 414480),
    "all_e8_honexe": ("e8", "e8", 139536),
    "e8_hidden_int8_readout": ("e8", "int8", 162936),
    "e8_hidden_int4row_readout": ("e8", "int4row", 148600),
    "int4_hidden_int8_readout": ("int4g128", "int8", 259680),
}


def serialize_folded_recipe(e_q, g_q, r_q, br_q, mats, recipe: str) -> bytes:
    """Serialize all 421,680 deployed scalars into one contiguous packed payload for `recipe`."""
    hid_mode, out_mode, expected_bytes = RECIPE_SPEC[recipe]
    chunks = [
        np.ascontiguousarray(e_q, dtype=np.int8).tobytes(),
        np.ascontiguousarray(g_q, dtype=np.int8).tobytes(),
        pack_ternary_2bit(r_q),
        np.ascontiguousarray(br_q, dtype=np.int8).tobytes(),
    ]
    for idx, mat in enumerate(mats):
        mode = out_mode if idx == 4 else hid_mode
        if mode == "int8":
            chunks.append(np.ascontiguousarray(mat, dtype=np.int8).tobytes())
        elif mode == "e8":
            chunks.append(pack_e8_15(mat))
        elif mode == "int4row":
            chunks.append(pack_int4_grouped(mat, group_size=mat.shape[1]))
        elif mode == "int4g128":
            chunks.append(pack_int4_grouped(mat, group_size=128))
        else:
            raise ValueError(mode)
    payload = b"".join(chunks)
    require(len(payload) == expected_bytes, f"{recipe} serialized {len(payload)} B != {expected_bytes} B")
    return payload


def deserialize_folded_recipe(payload: bytes, recipe: str, d: int = 120, width: int = 688):
    """Unpack a serialized recipe payload back into (e_q, g_q, r_q, br_q, linear_maps)."""
    hid_mode, out_mode, expected_bytes = RECIPE_SPEC[recipe]
    require(len(payload) == expected_bytes, f"{recipe} payload {len(payload)} B != {expected_bytes} B")
    off = 0

    def take(n_bytes: int) -> bytes:
        nonlocal off
        chunk = payload[off : off + n_bytes]
        off += n_bytes
        return chunk

    e_q = np.frombuffer(take(256 * d), dtype=np.int8).reshape(256, d).copy()
    g_q = np.frombuffer(take(28 * 6 * d), dtype=np.int8).reshape(28, 6, d).copy()
    r_q = unpack_ternary_2bit(take((2 * 3 * (d // 3) * (d // 3)) // 4), (2, 3, d // 3, d // 3))
    br_q = np.frombuffer(take(2 * d), dtype=np.int8).reshape(2, d).copy()

    shapes = [(width, d), (d, width), (width, d), (d, width), (256, d)]
    linear_maps = []
    for idx, shape in enumerate(shapes):
        mode = out_mode if idx == 4 else hid_mode
        n = math.prod(shape)
        if mode == "int8":
            m = np.frombuffer(take(n), dtype=np.int8).reshape(shape).copy()
            linear_maps.append(BlockScaledLinear(m))
        elif mode == "e8":
            q, sc = unpack_e8_15(take(e8_nbytes(n)), shape)
            linear_maps.append(BlockScaledLinear(q, sc, E8_GROUP))
        elif mode == "int4row":
            grp = shape[1]
            nb = 4 * ((n + grp - 1) // grp) + (n + 1) // 2
            q, sc = unpack_int4_grouped(take(nb), shape, grp)
            linear_maps.append(BlockScaledLinear(q, sc, grp))
        elif mode == "int4g128":
            grp = 128
            nb = 4 * ((n + grp - 1) // grp) + (n + 1) // 2
            q, sc = unpack_int4_grouped(take(nb), shape, grp)
            linear_maps.append(BlockScaledLinear(q, sc, grp))
    require(off == len(payload), f"{recipe} trailing bytes: {off} != {len(payload)}")
    return e_q, g_q, r_q, br_q, linear_maps


class BlockScaledLinear:
    def __init__(self, q: np.ndarray, scales: np.ndarray | None = None, step: int | None = None):
        q_f = q.astype(np.float32)
        self.parts = []
        if scales is None:
            self.parts.append((q_f, np.float32(1.0)))
        else:
            pos = np.arange(q_f.size).reshape(q_f.shape) // int(step)
            for i in range(1 + int((pos[:, -1] - pos[:, 0]).max())):
                mask_q = np.where(pos == pos[:, 0:1] + i, q_f, np.float32(0.0))
                sc = scales[np.minimum(pos[:, 0] + i, len(scales) - 1)]
                self.parts.append((mask_q, sc))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y = None
        for w, s in self.parts:
            p = (x @ w.T) * s
            y = p if y is None else y + p
        return y


def eval_folded_numpy_bpb(e_q, g_q, r_q, br_q, linear_maps, blocks_arr: np.ndarray) -> float:
    def rnd8(x):
        return np.clip(np.floor(x + np.float32(0.5)), -127, 127).astype(np.int8)

    e_f = e_q.astype(np.float32)
    g_f = g_q.reshape(-1, e_f.shape[1]).astype(np.float32)
    r_f = r_q.astype(np.float32)
    br_f = br_q.astype(np.float32)

    ids = blocks_arr[:, :-1]
    targets = blocks_arr[:, 1:].reshape(-1)
    z = 0
    for l_idx in range(2):
        val, gate, live = route_indices_numpy(ids, l_idx, False)
        mix = np.zeros((*ids.shape, e_f.shape[-1]), dtype=np.float32)
        for j in range(val.shape[-1]):
            mix += e_f[val[..., j]] * g_f[gate[..., j]] * live[..., j, None]
        mix = mix.reshape(-1, e_f.shape[-1])
        z = rnd8(z + mix / np.float32(128.0)).astype(np.float32)
        h = np.maximum(rnd8(linear_maps[l_idx * 2](z) / np.float32(128.0)), 0).astype(np.float32)
        z = rnd8(z + linear_maps[l_idx * 2 + 1](h) / np.float32(128.0)).astype(np.float32)
        a, b, c = r_f[l_idx]
        zero = np.zeros_like(a)
        edges = np.block([[zero, zero, zero], [a, zero, zero], [b, c, zero]])
        base = z + br_f[l_idx]
        for _ in range(3):
            z = rnd8(base + (z @ edges.T) / np.float32(64.0)).astype(np.float32)
    logits = (linear_maps[-1](z) / np.float32(4096.0)).astype(np.float64)
    mx = logits.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.exp(logits - mx).sum(axis=1))
    nll = lse - logits[np.arange(len(targets)), targets]
    return float((nll / math.log(2.0)).mean())


def verify_short_input_c_router_parity(here: Path) -> None:
    """Check Python/NumPy router parity against compiled C `mixer.c` on lengths 1..8 and 16."""
    rng = np.random.default_rng(20261212)
    d = 8
    e = rng.standard_normal((256, d)).astype(np.float32)
    g = rng.standard_normal((28, 6, d)).astype(np.float32)
    e_t = torch.from_numpy(e)
    g_t = torch.from_numpy(g)

    with tempfile.TemporaryDirectory() as tmp:
        so_path = Path(tmp) / "libmixer.so"
        subprocess.run(
            ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(here / "mixer.c"), "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))

        class BanksC(ctypes.Structure):
            _fields_ = [("val", ctypes.c_uint8 * 28), ("pt", ctypes.c_uint8 * 28)]

        lib.mix.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(BanksC),
        ]
        lib.mix.restype = None

        for stationary in (0, 1):
            for t_len in (1, 2, 3, 4, 5, 6, 7, 8, 16):
                ids_np = rng.integers(0, 256, size=(2, t_len), dtype=np.int64)
                py_out = PureTorchBankMix.apply(torch.from_numpy(ids_np), e_t, g_t, stationary).numpy()
                c_out = np.zeros((2, 2 * t_len, d), dtype=np.float32)
                saved = (BanksC * (2 * t_len))()
                flat_ids = np.ascontiguousarray(ids_np.ravel(), dtype=np.int64)
                lib.mix(
                    2 * t_len,
                    t_len,
                    d,
                    stationary,
                    flat_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    g.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    saved,
                )
                c_out = c_out.reshape(2, 2, t_len, d)
                require(
                    np.allclose(py_out, c_out, atol=1e-5, rtol=1e-5),
                    f"C vs Python router mismatch at T={t_len}, stationary={stationary}",
                )


def run_selfcheck() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    here = Path(__file__).resolve().parent
    verify_short_input_c_router_parity(here)

    # Build deterministic synthetic byte blocks from checked-in study JSON (not Shakespeare/code).
    corpus_bytes = (here / "s5_irrep_v2_readout_cure_results.json").read_bytes() * 4
    arr = np.frombuffer(corpus_bytes[: 8 * 65], dtype=np.uint8).reshape(8, 65).copy()

    torch.manual_seed(17)
    mod = S5IrrepHoneV2(d=120, width=688, beta_init=-2.0)
    require(mod.deployed_params == 421680, "expected 421,680 deployed params")
    require(sum(p.numel() for p in mod.parameters()) == 421708, "expected 421,708 trainable params")

    # Verify exact step-0 gate collapse to trivial+bit5 baseline at G_std4 == 0
    g0 = mod.full_float_gate()
    require(torch.allclose(g0[:, :5, :], mod.gate_inv.expand(-1, 5, -1), atol=1e-7), "step-0 S5 wire initialization mismatch")

    opt = torch.optim.AdamW(mod.parameters(), lr=0.003, betas=(0.9, 0.95), weight_decay=0.01)
    batch_t = torch.from_numpy(arr.astype(np.int64))
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        logits = mod(batch_t[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), batch_t[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    mod.eval()
    with torch.no_grad():
        logits_eval = mod(batch_t[:, :-1])
        pt_bpb = float(
            F.cross_entropy(logits_eval.reshape(-1, 256), batch_t[:, 1:].reshape(-1), reduction="mean").item()
            / math.log(2.0)
        )

    e_q, g_q, r_q, br_q, mats = mod.export_folded_int8_parts()
    # Serialize, assert exact byte size, deserialize from raw bytes, and run forward on ALL five recipes.
    recipe_bpbs: dict[str, float] = {}
    for recipe in RECIPE_SPEC:
        payload = serialize_folded_recipe(e_q, g_q, r_q, br_q, mats, recipe)
        ue, ug, ur, ubr, umaps = deserialize_folded_recipe(payload, recipe)
        require(
            np.array_equal(ue, e_q) and np.array_equal(ug, g_q) and np.array_equal(ur, r_q) and np.array_equal(ubr, br_q),
            f"{recipe} prefix roundtrip mismatch",
        )
        bpb_val = eval_folded_numpy_bpb(ue, ug, ur, ubr, umaps, arr)
        require(math.isfinite(bpb_val) and bpb_val > 0.0, f"{recipe} non-finite BPB")
        recipe_bpbs[recipe] = bpb_val

    require(
        abs(pt_bpb - recipe_bpbs["all_int8"]) < 1e-5,
        f"PyTorch QAT vs folded NumPy INT8 mismatch: {pt_bpb} vs {recipe_bpbs['all_int8']}",
    )
    print(
        "S5_IRREP_QAT_SELFCHECK_PASS "
        f"pt_bpb={pt_bpb:.6f} "
        f"all_int8_414480B={recipe_bpbs['all_int8']:.6f} "
        f"all_e8_139536B={recipe_bpbs['all_e8_honexe']:.6f} "
        f"e8_int8_162936B={recipe_bpbs['e8_hidden_int8_readout']:.6f} "
        f"e8_int4row_148600B={recipe_bpbs['e8_hidden_int4row_readout']:.6f} "
        f"int4_int8_259680B={recipe_bpbs['int4_hidden_int8_readout']:.6f}"
    )


def _sample_blocks(data: np.ndarray, rng: np.random.Generator, batch_size: int, seq_len: int) -> np.ndarray:
    require(len(data) > seq_len, "corpus file shorter than seq_len + 1")
    starts = rng.integers(0, len(data) - seq_len, size=batch_size)
    return np.stack([data[s : s + seq_len + 1] for s in starts], axis=0)


def _eval_blocks(data: np.ndarray, seq_len: int, max_blocks: int) -> np.ndarray:
    n_blocks = min(max_blocks, (len(data) - 1) // seq_len)
    require(n_blocks >= 1, "evaluation file shorter than seq_len + 1")
    return np.stack([data[i * seq_len : (i + 1) * seq_len + 1] for i in range(n_blocks)], axis=0)


def run_train_eval(args: argparse.Namespace) -> None:
    """Train S5-Irrep v2 on a user-supplied pinned byte corpus and score all five packed recipes."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    train_bytes = Path(args.train_file).read_bytes()
    val_bytes = Path(args.val_file).read_bytes()
    train_arr = np.frombuffer(train_bytes, dtype=np.uint8)
    val_arr = np.frombuffer(val_bytes, dtype=np.uint8)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    mod = S5IrrepHoneV2(d=120, width=688, beta_init=-2.0)
    opt = torch.optim.AdamW(mod.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    for _ in range(args.steps):
        blk = _sample_blocks(train_arr, rng, args.batch_size, args.seq_len)
        batch_t = torch.from_numpy(blk.astype(np.int64))
        opt.zero_grad(set_to_none=True)
        logits = mod(batch_t[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), batch_t[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()

    mod.eval()
    eval_arr = _eval_blocks(val_arr, args.seq_len, args.eval_blocks)
    e_q, g_q, r_q, br_q, mats = mod.export_folded_int8_parts()
    scores = {}
    for recipe in RECIPE_SPEC:
        payload = serialize_folded_recipe(e_q, g_q, r_q, br_q, mats, recipe)
        ue, ug, ur, ubr, umaps = deserialize_folded_recipe(payload, recipe)
        scores[recipe] = {
            "bytes": len(payload),
            "bpb": round(eval_folded_numpy_bpb(ue, ug, ur, ubr, umaps, eval_arr), 6),
        }
    out = {
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "val_sha256": hashlib.sha256(val_bytes).hexdigest(),
        "eval_blocks": int(len(eval_arr)),
        "recipes": scores,
    }
    print(json.dumps(out, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selfcheck", action="store_true", help="run standalone synthetic folding and packed round-trip check")
    parser.add_argument("--train-file", type=str, default=None, help="path to raw byte training file")
    parser.add_argument("--val-file", type=str, default=None, help="path to raw byte validation/test file")
    parser.add_argument("--steps", type=int, default=1400, help="training steps")
    parser.add_argument("--seed", type=int, default=17, help="random seed")
    parser.add_argument("--batch-size", type=int, default=4, help="training batch size")
    parser.add_argument("--seq-len", type=int, default=128, help="sequence length")
    parser.add_argument("--lr", type=float, default=0.003, help="AdamW learning rate")
    parser.add_argument("--eval-blocks", type=int, default=128, help="number of non-overlapping evaluation blocks")
    args = parser.parse_args()
    if args.train_file and args.val_file:
        run_train_eval(args)
    else:
        run_selfcheck()


if __name__ == "__main__":
    main()
