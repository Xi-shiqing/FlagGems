"""Use summed input exponents and the leading partial panel of a BF16 split.

Finite normal BF16 inputs in the guard range have exact FP32 products.
A product contributes <2^27 integer units, eight such terms plus the
previous carry fit in a signed int32. Keep the existing wide fallback.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import residency19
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
    xa = (x.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) & 255
    xb = (y.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) & 255
    ex = tl.where((xa == 0) | (xb == 0), 0, xa + xb - 127)
    e = tl.maximum(tl.abs(acc).to(tl.int32, bitcast=True) >> 23, tl.max(ex, 1)) - 152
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
                    # A partial leading panel is followed by full 32-element panels.
                    residue = (length - 1) % 32 + 1
                    j = g * 8 + lanes
                    k = start + j - tl.where(j >= residue, pad, 0)
                    use = (j < residue) | (j >= residue + pad)
                    valid = (
                        select[:, None] & use[None, :] & (k[None, :] < start + length)
                    )
                    a = tl.load(A + row[:, None] * SA + k[None, :], valid, 0.0)
                    b = tl.load(B + col[:, None] * SB + k[None, :], valid, 0.0)
                    acc = _step(acc, a, b)
                total += acc
            tl.store(C + ids, total, select)


def compute(a, b, c, span, words=16):
    m, k = a.shape
    n = b.size(1)
    assert (
        0 < k <= 1024 and a.stride(1) == b.stride(0) == 1 and span > 0 and span % 8 == 0
    )
    assert c.dtype == torch.bfloat16 and c.is_contiguous()
    with torch.cuda.device(a.device):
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
            _range[(triton.cdiv(rows * k, 512),)](
                z, bad, rows, k, stride, 512, num_warps=4
            )
        _fix[(triton.cdiv(m * n, words),)](
            a,
            b,
            c,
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
    return c


@contextmanager
def install(chooser=residency19.choose):
    stock = base.compute
    hits = Counter()

    def dispatch(a, b, c):
        m, k = a.shape
        n = b.shape[1]
        prev = base.partition(m, n, k)
        target = chooser(m, n, k)
        if target == prev:
            return stock(a, b, c)
        hits[(m, n, k, prev, target)] += 1
        return compute(a, b, c, target)

    with patch.object(base, "compute", dispatch):
        yield hits
