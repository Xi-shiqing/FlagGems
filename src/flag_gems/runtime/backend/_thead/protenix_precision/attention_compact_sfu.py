"""Integer interpolation plus a packed rounding correction for exp2 and reciprocal."""

import lzma
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@lru_cache(maxsize=1)
def cpu_tables():
    raw = lzma.decompress(Path(__file__).with_name("signed_gate_delta.xz").read_bytes())
    if (
        sha256(raw).hexdigest()
        != "cf8c1d24fcf40d5e875c1bcd3a63101935a5e47246256b4bacead70236d7cd01"
    ):
        raise ValueError("wrong source for elementary-function coefficients")
    source = np.frombuffer(raw, dtype=np.uint8)
    anchors = []
    corrections = []
    for length, offset, fn in (
        (1 << 23, 0, lambda x: 1.0 / (1.0 + x)),
        (1 << 24, 25165824, lambda x: np.exp2(-x)),
    ):

        def target(index):
            pos = index + offset
            corr = ((source[pos >> 1] >> (4 * (pos & 1))) & 15).astype(np.int32) - 8
            return (
                fn(index.astype(np.float64) / length).astype(np.float32).view(np.int32)
                + corr
            )

        start = target(np.arange(0, length, 1024, dtype=np.int32))
        start = np.append(start, np.int32(0x3F000000)).astype(np.int32)
        packed = np.empty(length // 2, dtype=np.uint8)
        for i in range(0, length, 1 << 18):
            idx = np.arange(i, min(i + (1 << 18), length), dtype=np.int32)
            seg = idx >> 10
            predicted = start[seg] + (
                ((start[seg + 1] - start[seg]) * (idx & 1023)) >> 10
            )
            diff = target(idx) - predicted
            if diff.min() < -8 or diff.max() > 7:
                raise ValueError("correction does not fit four bits")
            nibble = (diff + 8).astype(np.uint8)
            packed[i // 2 : (i + len(idx)) // 2] = nibble[::2] | (nibble[1::2] << 4)
        anchors.append(start)
        corrections.append(packed)
    return np.concatenate(anchors), np.concatenate(corrections)


@lru_cache(maxsize=8)
def constants(device):
    anchors, corr = (torch.from_numpy(a).to(device) for a in cpu_tables())
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return anchors, corr, event


@triton.jit
def _word(index, anchor, corr, exp: tl.constexpr):
    if exp:
        anchor += 8193
        corr += 4194304
    seg = index >> 10
    left = tl.load(anchor + seg)
    right = tl.load(anchor + seg + 1)
    approx = left + (((right - left) * (index & 1023)) >> 10)
    pair = tl.load(corr + (index >> 1)).to(tl.int32)
    return approx + (((pair >> (4 * (index & 1))) & 15) - 8)


@triton.jit
def expneg(x, anchor, corr):
    mag = tl.minimum(-x, 126.0)
    power = mag.to(tl.int32)
    frac = mag - power.to(tl.float32)
    idx = (frac * 16777216.0).to(tl.int32) & 16777215
    word = _word(idx, anchor, corr, True) - power * 8388608
    return tl.where(
        x < -126.0,
        0.0,
        tl.where(
            frac == idx.to(tl.float32) * 5.9604644775390625e-8,
            word.to(tl.float32, bitcast=True),
            tl.exp2(x),
        ),
    )


@triton.jit
def inverse(x, anchor, corr):
    bits = x.to(tl.int32, bitcast=True)
    exponent = ((bits >> 23) & 255) - 127
    return (_word(bits & 8388607, anchor, corr, False) - exponent * 8388608).to(
        tl.float32, bitcast=True
    )
