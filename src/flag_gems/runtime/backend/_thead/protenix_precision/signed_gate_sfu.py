"""Reproduce signed FP32 exp2 and reciprocal on normal gate inputs."""

import hashlib
import lzma
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl


@lru_cache(maxsize=8)
def constants(device):
    raw = lzma.decompress(Path(__file__).with_name("signed_gate_delta.xz").read_bytes())
    if (
        hashlib.sha256(raw).hexdigest()
        != "cf8c1d24fcf40d5e875c1bcd3a63101935a5e47246256b4bacead70236d7cd01"
    ):
        raise ValueError("invalid signed FP32 function table")
    table = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device)
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return table, event


@triton.jit
def _delta(TABLE, index):
    byte = tl.load(TABLE + (index >> 1)).to(tl.int32)
    return ((byte >> (4 * (index & 1))) & 15) - 8


@triton.jit
def _sigmoid(gate, TABLE):
    t = (-gate) * 1.4426950408889634
    magnitude = tl.minimum(tl.abs(t), 127.99999237060547)
    power = magnitude.to(tl.int32)
    index = ((magnitude - power.to(tl.float32)) * 16777216.0).to(tl.int32) & 16777215
    fraction = index.to(tl.float64) * 5.9604644775390625e-8
    fraction = tl.where(t < 0.0, -fraction, fraction)
    z = fraction * 0.6931471805599453094
    # Taylor at zero for |z| <= log(2). Evaluate in double before the FP32 cast.
    poly = tl.full(gate.shape, 1.0, tl.float64)
    for j in tl.static_range(16):
        poly = tl.fma(poly, z / (16 - j), 1.0)
    base = poly.to(tl.float32).to(tl.int32, bitcast=True)
    # Table entries are packed in nibbles: reciprocal, positive exp2, negative exp2.
    offset = 8388608 + tl.where(t < 0.0, 16777216, 0)
    shift = tl.where(t < 0.0, -power, power)
    expword = base + _delta(TABLE, index + offset) + (shift * 8388608)
    exponential = tl.where(
        t < -126.0,
        0.0,
        tl.where(t >= 128.0, float("inf"), expword.to(tl.float32, bitcast=True)),
    )
    denom = 1.0 + exponential
    bits = denom.to(tl.uint32, bitcast=True)
    idx = (bits & 8388607).to(tl.int32)
    exponent = ((bits >> 23) & 255).to(tl.int32) - 127
    normalized = (idx + 1065353216).to(tl.float32, bitcast=True)
    ideal = (1.0 / normalized.to(tl.float64)).to(tl.float32)
    reciprocal = (
        ideal.to(tl.int32, bitcast=True) + _delta(TABLE, idx) - exponent * 8388608
    )
    # Scaled division handles an infinite or very large denominator.
    ans = tl.where(
        exponent >= 126,
        (1.0 / denom.to(tl.float64)).to(tl.float32),
        reciprocal.to(tl.float32, bitcast=True),
    )
    return tl.where(gate == gate, ans, gate)
