"""Dispatch the BF16 reduction repair using one warp per 256 flags."""

from contextlib import contextmanager
from unittest.mock import patch

import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import interval_long_mm
from .group_rz13 import _aligned


@triton.jit
def _rank(
    A,
    B,
    C,
    F,
    M,
    N,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BLOCK: tl.constexpr,
    LANES: tl.constexpr,
):
    begin = tl.program_id(0) * BLOCK
    ix = tl.arange(0, BLOCK)
    flags = tl.load(F + begin + ix, begin + ix < M * N, 0).to(tl.int32)
    offsets = tl.arange(0, 32)
    packed = tl.sum(
        tl.reshape(flags, (BLOCK // 32, 32)).to(tl.uint32) << offsets[None, :], 1
    ).to(tl.int32)
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, LANES)
        k = tl.arange(0, 16)
        for batch in range(tl.cdiv(count, LANES)):
            q = batch * LANES + lane
            loc = tl.minimum(q, count - 1)
            column = tl.sum((end[None, :] <= loc[:, None]).to(tl.int32), 1)
            rank = loc - tl.gather(end - pop, column, 0)
            b = tl.gather(packed, column, 0).to(tl.uint32)
            bit = tl.full((LANES,), 0, tl.int32)
            for shift in tl.static_range(4, -1, -1):
                n = 1 << shift
                low = b & ((1 << n) - 1)
                amount = libdevice.popc(low.to(tl.int32)).to(tl.int32)
                skip = rank >= amount
                bit += tl.where(skip, n, 0)
                b = tl.where(skip, b >> n, low).to(tl.uint32)
                rank -= tl.where(skip, amount, 0)
            pos = begin + column * 32 + bit
            row = pos // N
            col = pos % N
            head = tl.full((LANES,), 0.0, tl.float32)
            for step in range(tl.cdiv(K, 16)):
                kk = step * 16 + k
                live = (q[:, None] < count) & (kk[None, :] < K)
                a = tl.load(A + row[:, None] * SA[0] + kk[None, :] * SA[1], live, 0.0)
                rhs = tl.load(B + kk[None, :] * SB[0] + col[:, None] * SB[1], live, 0.0)
                head = _aligned(head, a, rhs)
            tl.store(C + pos, head, q < count)


@contextmanager
def install():
    original = interval_long_mm._fix
    stats = {"launches": 0}

    class Rollup:
        def __getitem__(self, grid):
            def invoke(a, b, c, f, m, n, k, sa, sb, window, rows, **options):
                args = (a, b, c, f, m, n, k, sa, sb)
                if (window, rows) != (1024, 16) or grid != (
                    triton.cdiv(m * n, window),
                ):
                    return original[grid](*args, window, rows, **options)
                stats["launches"] += 1
                options["num_warps"] = 1
                return _rank[(triton.cdiv(m * n, 256),)](*args, 256, 16, **options)

            return invoke

    with patch.object(interval_long_mm, "_fix", Rollup()):
        yield stats
