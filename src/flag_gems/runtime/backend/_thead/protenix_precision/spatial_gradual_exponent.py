"""FP32 range reduction and fixed-point interpolation for the spatial softmax exponential."""

import hashlib
import lzma
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def _coefficients():
    raw = lzma.decompress(Path(__file__).with_name("signed_gate_delta.xz").read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "cf8c1d24fcf40d5e875c1bcd3a63101935a5e47246256b4bacead70236d7cd01"
    ):
        raise ValueError("invalid elementary-function coefficients")
    src = np.frombuffer(raw, np.uint8)
    size = 1 << 24
    anchors = []
    blocks = []
    for sign, start in ((1, 1 << 23), (-1, 3 << 23)):

        def evaluate(idx):
            position = start + idx
            delta = ((src[position >> 1] >> (4 * (position & 1))) & 15).astype(
                np.int32
            ) - 8
            return np.exp2(sign * idx.astype("d") / size).astype("f").view("i") + delta

        points = evaluate(np.arange(0, size, 1024, dtype="i"))
        points = np.append(
            points, np.array([2.0 if sign == 1 else 0.5], dtype="f").view("i")
        )
        packed = np.empty(size // 2, np.uint8)
        for i in range(0, size, 1 << 18):
            x = np.arange(i, i + (1 << 18), dtype="i")
            s = x >> 10
            delta = evaluate(x) - (
                points[s] + (((points[s + 1] - points[s]) * (x & 1023)) >> 10)
            )
            if delta.min() < -8 or delta.max() > 7:
                raise ValueError("interpolation error outside stored precision")
            nibble = (delta + 8).astype("B")
            packed[i // 2 : (i + x.size) // 2] = nibble[::2] | (nibble[1::2] << 4)
        anchors.append(points)
        blocks.append(packed)
    return np.concatenate(anchors), np.concatenate(blocks)


@lru_cache(maxsize=8)
def constants(device):
    a, b = (torch.from_numpy(t).to(device) for t in _coefficients())
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return a, b, event


@triton.jit
def exponent(x, A, B):
    # After saturation, rounding down the fused multiply-add is an integer floor.
    t = tl.minimum(tl.maximum(tl.fma(x, 0.005724980030208826, 0.5), 0.0), 1.0)
    n = tl.floor(t.to(tl.float64) * 252.0).to(tl.int32) - 126
    r = tl.fma(x, 1.4426950216293335, -n.to(tl.float32))
    r = tl.fma(x, 1.925963033500011e-8, r)
    mag = tl.minimum(tl.abs(r), 127.0)
    whole = mag.to(tl.int32)
    frac = ((mag - whole.to(tl.float32)) * 16777216.0).to(tl.int32) & 16777215
    part = (frac >> 10) + tl.where(r < 0.0, 16385, 0)
    low = tl.load(A + part)
    h = tl.load(A + part + 1)
    interp = low + (((h - low) * (frac & 1023)) >> 10)
    byte = tl.load(B + tl.where(r < 0.0, 8388608, 0) + (frac >> 1)).to(tl.int32)
    raw = interp + (((byte >> (4 * (frac & 1))) & 15) - 8)
    scale = n + tl.where(r < 0.0, -whole, whole)
    # Scale the positive significand using integers so subnormals survive FTZ arithmetic.
    base_exp = (raw >> 23) & 255
    target = base_exp + scale
    significand = (raw & 8388607) | 8388608
    shift = tl.maximum(1, tl.minimum(24, 1 - target))
    high = significand >> shift
    residual = significand - (high << shift)
    half = 1 << (shift - 1)
    rounded = high + ((residual > half) | ((residual == half) & ((high & 1) != 0))).to(
        tl.int32
    )
    bits = tl.where(
        target > 0,
        (target << 23) | (raw & 8388607),
        tl.where(target >= -23, rounded, 0),
    )
    return tl.where(
        x != x, x, tl.where(x < -104.0, 0, bits).to(tl.float32, bitcast=True)
    )
