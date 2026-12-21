"""FP32 weight-only layer normalization with native zero handling in its final multiplication."""

import torch
import triton
import triton.language as tl

from .delta_norm import _device_constants, _inverse_sqrt
from .delta_norm import forward as standard


@triton.jit
def _signed_flush(x):
    bits = x.to(tl.uint32, bitcast=True)
    return tl.where((bits & 0x7FFFFFFF) < 0x00800000, bits & 0x80000000, bits).to(
        tl.float32, bitcast=True
    )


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
        w = tl.load(W + col, col < N, other=1.0)
        v = _signed_flush(tl.fma(_signed_flush(v), _signed_flush(w[None, :]), 0.0))
        tl.store(Y + row[:, None] * N + col[None, :], v, valid)


def forward(x, weight, bias, eps, mode=0):
    if weight is None or bias is not None or x.dtype != torch.float32:
        return standard(x, weight, bias, eps, mode=mode)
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
