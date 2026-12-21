"""Reproduce groups of eight exact BF16 products with 32-bit arithmetic.

For nonzero |a|,|b| in [2^-42,2^42) every product is represented exactly
in IEEE FP32. Values are multiples of 2^-98. Including carry, the finest
needed grid has exponent -123. Each aligned term has magnitude below
2^26, so the signed sum of 9 terms fits int32. Round only that sum
toward zero. Use the original wide path whenever either input is outside
these bounds, including NaN, infinity or subnormal inputs.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import direction19 as d
from . import evenpages19
from . import split_bf16_mm as base


@triton.jit
def _range(
    X, BAD, ROWS: tl.constexpr, K: tl.constexpr, LD: tl.constexpr, B: tl.constexpr
):
    p = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + (p // K) * LD + p % K, p < ROWS * K, 0.0)
    mag = x.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
    outside = ((mag != 0) & (mag < 85 * 128)) | (mag >= 169 * 128)
    if tl.max(outside.to(tl.int32), 0) != 0:
        tl.atomic_or(BAD, 1, sem="relaxed")


@triton.jit
def _step(acc, x, y):
    xy = x.to(tl.float32) * y.to(tl.float32)
    mag = tl.maximum(tl.abs(acc), tl.max(tl.abs(xy), 1))
    e = (mag.to(tl.int32, bitcast=True) >> 23) - 152
    e = tl.maximum(e, -123)
    r = ((127 - e) << 23).to(tl.float32, bitcast=True)
    scale = ((127 + e) << 23).to(tl.float32, bitcast=True)
    v = (xy * r[:, None]).to(tl.int32)
    a = (acc * r).to(tl.int32)
    s = a + tl.sum(v, 1)
    pos = libdevice.uint2float_rz(tl.abs(s).to(tl.uint32))
    return tl.where(s < 0, -pos, pos) * scale


@triton.jit
def _fix(
    A,
    B,
    C,
    F,
    BAD,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    PART: tl.constexpr,
    ROWS: tl.constexpr,
):
    if tl.load(BAD) != 0:
        base._correct(A, B, C, F, M, N, K, SA, SB, PART, 8, ROWS)
    else:
        ids = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        select = tl.load(F + ids, ids < M * N, 0) != 0
        if tl.sum(select.to(tl.int32), 0) > 0:
            row = ids // N
            col = ids % N
            lanes = tl.arange(0, 8)
            total = tl.full((ROWS,), 0, tl.float32)
            for part in range(tl.cdiv(K, PART)):
                start = part * PART
                length = tl.minimum(PART, K - start)
                pad = (8 - length % 8) % 8
                acc = tl.full((ROWS,), 0.0, tl.float32)
                for g in range(tl.cdiv(length, 8)):
                    k = start + g * 8 + lanes - pad
                    valid = (
                        select[:, None]
                        & (k[None, :] >= start)
                        & (k[None, :] < start + length)
                    )
                    a = tl.load(A + row[:, None] * SA + k[None, :], valid, 0.0)
                    b = tl.load(B + col[:, None] * SB + k[None, :], valid, 0.0)
                    acc = _step(acc, a, b)
                total += acc
            tl.store(C + ids, total, select)


def refine(a, b, c, old, target, record=None, words=16, values=None):
    m, k = a.shape
    n = b.size(1)
    assert 0 < k <= 1024 and a.stride(1) == b.stride(0) == 1
    assert c.dtype == torch.bfloat16 and c.is_contiguous()
    flags = torch.empty((m, n), device=a.device, dtype=torch.uint8)
    base._fast[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    bad = torch.zeros(1, dtype=torch.int32, device=a.device)
    for z, rows, stride in ((a, m, a.stride(0)), (b, n, b.stride(1))):
        _range[(triton.cdiv(rows * k, 512),)](z, bad, rows, k, stride, 512, num_warps=4)
    x = torch.empty_like(c, dtype=torch.float32) if old != target else c
    y = torch.empty_like(x) if old != target else None
    for out, span in ((x, old), (y, target)):
        if out is None:
            continue
        _fix[(triton.cdiv(m * n, words),)](
            a,
            b,
            out,
            flags,
            bad,
            m,
            n,
            k,
            a.stride(0),
            b.stride(1),
            span,
            words,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    if values is not None:
        values.extend([bad, flags, x, y])
    if y is None:
        return c
    grid = (triton.cdiv(m * n, 16),)
    delta = torch.empty(grid, device=a.device, dtype=torch.int64)
    d._gain[grid](
        a,
        b,
        x,
        y,
        flags,
        c,
        delta,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        16,
        32,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    delta = d._total(delta)
    d._apply[(triton.cdiv(m * n, 256),)](
        x,
        y,
        flags,
        c,
        delta,
        m * n,
        256,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if record is not None:
        d.audit(a, b, c, flags, x, y, old, target, delta, record)
    return c


@contextmanager
def install(observe=False, all_shapes=False, words=16):
    stock = base.compute
    count = Counter()
    records = [] if observe else None

    def call(a, b, c):
        m, k = a.shape
        n = b.size(1)
        active = base.partition(m, n, k)
        target = evenpages19.choose(m, n, k)
        count[m, n, k, active, target] += 1
        if active == target and not all_shapes:
            return stock(a, b, c)
        return refine(a, b, c, active, target, records, words)

    with patch.object(base, "compute", call):
        yield count, records
