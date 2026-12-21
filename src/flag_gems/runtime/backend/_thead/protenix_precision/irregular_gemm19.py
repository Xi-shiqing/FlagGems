"""Bit-ordered BF16 dot products for sparse output grids with unaligned widths.

Each independent K partition produces a float32 partial. Within a partition
align products on the same binary grid as the double-precision emulation.
The second kernel adds FP32 partials in their original order, with one BF16
conversion at the store. No host readback or per-input tuning.
"""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import partitioned_long_mm as prior
from .bf_operand_scale_group import _group
from .vetted_group13 import check_range


@triton.jit
def _eight(head, x, y):
    tl.static_assert(x.shape[1] == 8)
    # check_range admits zero and magnitudes in [2**-42, 2**42).
    # Every product is exact in FP32 and a multiple of 2**-98.
    # A zero operand can only select a grid <= 2**-111.
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    ae = tl.abs(a).to(tl.int32, bitcast=True) >> 23
    be = tl.abs(b).to(tl.int32, bitcast=True) >> 23
    he = tl.abs(head).to(tl.int32, bitcast=True) >> 23
    unit = tl.maximum(tl.maximum(tl.max(ae + be, 1) - 279, he - 152), -109)
    scale = ((127 - unit) << 23).to(tl.float32, bitcast=True)
    # Each product is strictly below 2**27 units, the carried value
    # below 2**26. Eight signed terms plus carry fit in int32.
    block = tl.sum(((a * b) * scale[:, None]).to(tl.int32), 1)
    z = block + (head * scale).to(tl.int32)
    value = libdevice.uint2float_rz(tl.abs(z).to(tl.uint32))
    return tl.where(z < 0, -value, value) * ((127 + unit) << 23).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _partial(
    A,
    B,
    W,
    BAD,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PART: tl.constexpr,
    ROWS: tl.constexpr,
):
    tl.static_assert(PART % 8 == 0 and K % 8 == 0)
    p = tl.program_id(1)
    ids = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    valid = ids < M * N
    pos = tl.minimum(ids, M * N - 1)
    ax = pos // N * K
    by = pos % N * K
    start = p * PART
    h = tl.full((ROWS,), 0.0, tl.float32)
    j = tl.arange(0, 8)
    if tl.load(BAD) != 0:
        for i in range(tl.minimum(PART, K - start) // 8):
            off = start + i * 8 + j
            x = tl.load(A + ax[:, None] + off[None, :])
            y = tl.load(B + by[:, None] + off[None, :])
            h = _group(h, x, y)
    else:
        for i in range(tl.minimum(PART, K - start) // 8):
            off = start + i * 8 + j
            x = tl.load(A + ax[:, None] + off[None, :])
            y = tl.load(B + by[:, None] + off[None, :])
            h = _eight(h, x, y)
    tl.store(W + p * (M * N) + ids, h, valid)


@triton.jit
def _merge(W, C, SIZE: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = ids < SIZE
    acc = tl.zeros((BLOCK,), tl.float32)
    for i in range(COUNT):
        acc += tl.load(W + i * SIZE + ids, live, 0.0)
    tl.store(C + ids, acc, live)


def run(a, b, c, rows=16, warps=1):
    m, k = a.shape
    n = b.size(1)
    part = prior.partition(m, n, k)
    count = triton.cdiv(k, part)
    with torch.cuda.device(a.device):
        w = torch.empty((count, m, n), device=a.device, dtype=torch.float32)
        bad = torch.zeros(1, dtype=torch.int32, device=a.device)
        for x in (a, b):
            check_range[(triton.cdiv(x.numel(), 4096),)](
                x, bad, x.numel(), 4096, num_warps=4
            )
        _partial[(triton.cdiv(m * n, rows), count)](
            a,
            b,
            w,
            bad,
            m,
            n,
            k,
            part,
            rows,
            num_warps=warps,
            num_stages=1,
            enable_fp_fusion=False,
        )
        _merge[(triton.cdiv(m * n, 256),)](
            w, c, m * n, count, 256, num_warps=2, num_stages=1, enable_fp_fusion=False
        )
    return c


@contextmanager
def install():
    with patch.object(prior, "compute", run), prior.install() as counts:
        yield counts
