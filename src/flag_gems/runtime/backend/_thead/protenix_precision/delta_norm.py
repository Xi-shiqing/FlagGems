"""FP32 affine normalization with vectorized input and ordered lane statistics."""

import hashlib
import lzma
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl

from .sfu_constants import constants


@lru_cache(maxsize=8)
def _device_constants(device):
    data = np.frombuffer(constants(), dtype="<f4").copy()
    table = torch.from_numpy(data).to(device)
    packed = Path(__file__).with_name("rsqrt_delta.xz").read_bytes()
    raw = lzma.decompress(packed)
    if (
        hashlib.sha256(raw).hexdigest()
        != "e9ddb85e367535eb171c18058506b1395295b0c760d7b37c64e01afb9b1e7a26"
    ):
        raise ValueError("Invalid reciprocal-square-root arithmetic constants")
    delta = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device)
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(device))
    return table, delta, ready


@triton.jit
def _inverse_sqrt(x, table):
    bits = x.to(tl.uint32, bitcast=True)
    raw_exp = ((bits >> 23) & 255).to(tl.int32)
    e = raw_exp - 127
    mant = bits & 0x7FFFFF
    idx = ((e & 1).to(tl.uint32) << 23) | mant
    # Normalization keeps the address independent of the exponent scale.
    normalized = (0x3F800000 + idx).to(tl.float32, bitcast=True)
    ideal = (1.0 / tl.sqrt(normalized.to(tl.float64))).to(tl.float32)
    packed = tl.load(table + (idx >> 1)).to(tl.int32)
    ulps = ((packed >> ((idx & 1) * 4)) & 15).to(tl.int32) - 8
    bits_normal = ideal.to(tl.int32, bitcast=True) + ulps - ((e >> 1) * 8388608)
    normal = bits_normal.to(tl.float32, bitcast=True)
    return tl.where((x > 0.0) & (raw_exp > 0) & (raw_exp < 255), normal, tl.rsqrt(x))


@triton.jit
def _forward(
    X,
    W,
    B,
    Y,
    TABLE,
    DELTA,
    M,
    EPS,
    N: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    STAGES: tl.constexpr,
    MODE: tl.constexpr,
    BF: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, L)
    mu = tl.full((R, L), 0.0, tl.float32)
    m2 = tl.full((R, L), 0.0, tl.float32)
    count = tl.full((R, L), 0.0, tl.float32)
    for j in tl.static_range(triton.cdiv(N, V * L) * V):
        col = (j // V) * V * L + lane * V + j % V
        x = tl.load(
            X + row[:, None] * N + col[None, :],
            (row[:, None] < M) & (col[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        valid = col[None, :] < N
        delta = x - mu
        reciprocal = tl.load(TABLE + 1024 + j + 1)
        next_mu = tl.fma(delta, reciprocal, mu)
        m2 = tl.where(valid, tl.fma(delta, x - next_mu, m2), m2)
        mu = tl.where(valid, next_mu, mu)
        count += valid.to(tl.float32)
    for depth in tl.static_range(STAGES):
        perm = tl.broadcast_to((lane ^ (L >> (depth + 1)))[None, :], (R, L))
        other = tl.gather(mu, perm, 1)
        other_m2 = tl.gather(m2, perm, 1)
        other_count = tl.gather(count, perm, 1)
        total = count + other_count
        frac = other_count * tl.load(TABLE + 1024 + total.to(tl.int32))
        delta = other - mu
        m2 = tl.where(
            other_count > 0.0, m2 + tl.fma((delta * delta) * count, frac, other_m2), m2
        )
        mu = tl.where(other_count > 0.0, tl.fma(delta, frac, mu), mu)
        count = total
    var = tl.maximum(m2 * tl.load(TABLE + 1024 + count.to(tl.int32)), 0.0) + EPS
    inv = _inverse_sqrt(var, DELTA)
    for j in tl.static_range(triton.cdiv(N, V * L) * V):
        col = (j // V) * V * L + lane * V + j % V
        valid = (row[:, None] < M) & (col[None, :] < N)
        x = tl.load(X + row[:, None] * N + col[None, :], valid, other=0.0).to(
            tl.float32
        )
        v = (x - mu) * inv
        if W is not None:
            w = tl.load(W + col, col < N, other=1.0).to(tl.float32)
            if BF:
                w = w.to(tl.bfloat16).to(tl.float32)
            if B is not None:
                b = tl.load(B + col, col < N, other=0.0).to(tl.float32)
                if BF:
                    b = b.to(tl.bfloat16).to(tl.float32)
                v = tl.fma(v, w[None, :], b[None, :])
            else:
                v = v * w[None, :]
        elif B is not None:
            b = tl.load(B + col, col < N, other=0.0).to(tl.float32)
            if BF:
                b = b.to(tl.bfloat16).to(tl.float32)
            v += b[None, :]
        tl.store(Y + row[:, None] * N + col[None, :], v, valid)


def forward(x, weight, bias, eps, mode=0):
    n = x.shape[-1]
    assert (
        x.is_cuda
        and x.is_contiguous()
        and x.dtype in (torch.float32, torch.bfloat16)
        and 0 < n <= 2048
    )
    assert all(
        t is None or t.is_contiguous() and t.numel() == n and t.device == x.device
        for t in (weight, bias)
    )
    bf = x.dtype == torch.bfloat16
    v = next(k for k in ((8, 4, 2, 1) if bf else (4, 2, 1)) if n % k == 0)
    lanes = min(32, triton.next_power_of_2(n // v))
    rows = x.numel() // n
    y = torch.empty_like(x)
    if rows:
        table, delta, ready = _device_constants(x.device)
        torch.cuda.current_stream(x.device).wait_event(ready)
        _forward[(triton.cdiv(rows, 8),)](
            x,
            weight,
            bias,
            y,
            table,
            delta,
            rows,
            eps,
            n,
            v,
            lanes,
            8,
            lanes.bit_length() - 1,
            mode,
            bf,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return y
