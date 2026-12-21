"""Refine BF16 split products with a range guard local to each output stripe.

For finite normal inputs, a BF16 product is an exact multiple of
2**(exp2_floor(a)+exp2_floor(b)-14). A sum of these exponents between
-109 and 104 guarantees that all non-zero terms are normal FP32, that
the minimum grid (2**-123) divides each term and that even 1024 products
have magnitude < 2**116. The wide path is used for unsupported stripes.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import residency19
from . import split_bf16_mm as base
from .tilecarry19 import _step


@triton.jit
def _rows(
    A,
    B,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    T: tl.constexpr,
    R: tl.constexpr,
):
    block = tl.program_id(0)
    col = tl.arange(0, T)
    lane = tl.arange(0, R)
    groups: tl.constexpr = tl.cdiv(M, R)
    if block < groups:
        row = block * R + lane
        ok = row < M
        x = tl.load(
            A + row[:, None] * SA + col[None, :], ok[:, None] & (col[None, :] < K), 0.0
        )
        addr = row
    else:
        row = (block - groups) * R + lane
        ok = row < N
        x = tl.load(
            B + row[:, None] * SB + col[None, :], ok[:, None] & (col[None, :] < K), 0.0
        )
        addr = row + M
    u = x.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
    # The high byte uses the largest exponent, the low byte the smallest nonzero.
    lo = tl.min(tl.where(u == 0, 32767, u), 1) >> 7
    hi = tl.max(u, 1) >> 7
    tl.store(OUT + addr, lo | (hi << 8), ok)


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
    OLD: tl.constexpr,
    FLAT: tl.constexpr,
):
    pos = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    select0 = tl.load(F + pos, pos < M * N, 0) != 0
    if tl.sum(select0.to(tl.int32), 0) == 0:
        return
    ra = tl.load(BAD + (pos // N), pos < M * N, 255)
    rb = tl.load(BAD + M + pos % N)
    al = ra & 255
    bl = rb & 255
    ah = ra >> 8
    bh = rb >> 8
    good = (
        (al != 0)
        & (bl != 0)
        & (ah < 255)
        & (bh < 255)
        & (al + bl >= 145)
        & (ah + bh <= 358)
    )
    if tl.sum((select0 & (~good)).to(tl.int32), 0) > 0:
        base._correct(A, B, C, F, M, N, K, SA, SB, PART, 8, ROWS)
    else:
        ids = pos
        select = select0
        ap = A + (ids // N) * SA
        bp = B + (ids % N) * SB
        lanes = tl.arange(0, 8)
        total = tl.full((ROWS,), 0.0, tl.float32)
        cut: tl.constexpr = K // PART * PART
        rem: tl.constexpr = K - cut
        gap: tl.constexpr = (-K) % 8
        place: tl.constexpr = cut + (rem - 1) % 32 + 1
        if FLAT:
            acc = tl.full((ROWS,), 0.0, tl.float32)
            for g in range(tl.cdiv(K, 8)):
                j = 8 * g + lanes
                k = tl.where(j >= place + gap, j - gap, j)
                valid = select[:, None] & (
                    (j[None, :] < place) | (j[None, :] >= place + gap)
                )
                a = tl.load(ap[:, None] + k[None, :], valid, 0.0)
                b = tl.load(bp[:, None] + k[None, :], valid, 0.0)
                acc = _step(acc, a, b)
                last = (((g + 1) % (PART // 8)) == 0) | (g == tl.cdiv(K, 8) - 1)
                total = tl.where(last, total + acc, total)
                acc = tl.where(last, 0.0, acc)
        else:
            for part in range(K // PART):
                acc = tl.full((ROWS,), 0.0, tl.float32)
                for g in range(PART // 8):
                    k = part * PART + 8 * g + lanes
                    valid = select[:, None]
                    a = tl.load(ap[:, None] + k[None, :], valid, 0.0)
                    b = tl.load(bp[:, None] + k[None, :], valid, 0.0)
                    acc = _step(acc, a, b)
                total += acc
            if rem != 0:
                acc = tl.full((ROWS,), 0.0, tl.float32)
                for g in range(tl.cdiv(rem, 8)):
                    j = cut + 8 * g + lanes
                    k = tl.where(j >= place + gap, j - gap, j)
                    valid = select[:, None] & (
                        (j[None, :] < place) | (j[None, :] >= place + gap)
                    )
                    a = tl.load(ap[:, None] + k[None, :], valid, 0.0)
                    b = tl.load(bp[:, None] + k[None, :], valid, 0.0)
                    acc = _step(acc, a, b)
                total += acc
        tl.store(C + ids, total, select)


def compute(
    a, b, c, span, words=16, flat=False, details=None, rows=4, warps=2, bwarps=4
):
    m, k = a.shape
    n = b.size(1)
    assert a.device == b.device == c.device and a.dtype == b.dtype == torch.bfloat16
    assert max(a.stride(0) * m, b.stride(1) * n, m * n) < 2**31
    assert (
        0 < k <= 1024 and a.stride(1) == b.stride(0) == 1 and span > 0 and span % 8 == 0
    )
    assert (
        c.dtype == torch.bfloat16
        and c.is_contiguous()
        and c.shape == (m, n)
        and b.shape == (k, n)
        and min(m, n) > 0
    )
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
        bounds = torch.empty((m + n,), dtype=torch.int32, device=a.device)
        _rows[(triton.cdiv(m, rows) + triton.cdiv(n, rows),)](
            a,
            b,
            bounds,
            m,
            n,
            k,
            a.stride(0),
            b.stride(1),
            triton.next_power_of_2(k),
            rows,
            num_warps=bwarps,
        )
        if details is not None:
            details.extend((bounds, flags))
        _fix[(triton.cdiv(m * n, words),)](
            a,
            b,
            c,
            flags,
            bounds,
            m,
            n,
            k,
            a.stride(0),
            b.stride(1),
            span,
            words,
            base.partition(m, n, k),
            flat,
            num_warps=warps,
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
