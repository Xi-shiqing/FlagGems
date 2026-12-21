"""Resolve BF16 midpoint ambiguity without increasing coherent rounding error.

A nearest correction can move many residuals in the same direction. When
both the channel and full sum errors grow, compare a same-distance rule
on longer chains. Only accept it with lower errors on both aggregates.
All decisions are made from the operator arguments on the device.
"""

import torch
import triton
import triton.language as tl

from .crossround20 import Cross
from .equalrow20 import _support
from .shieldtie20 import Observe, _assign
from .stripes20 import _propose


@triton.jit
def _score(INIT, STOCK, MAIN, A, F, T, OUT, STATS, N: tl.constexpr, D: tl.constexpr):
    band = tl.program_id(0)
    col = 128 * band + tl.arange(0, 128)
    bad = tl.zeros((128,), tl.int32)
    base = tl.zeros((128,), tl.float64)
    active = tl.zeros((128,), tl.float64)
    for r in range(N):
        p = r * D + col
        truth = tl.load(T + p)
        base += tl.load(STOCK + p).to(tl.float64) - truth
        active += tl.load(MAIN + p).to(tl.float64) - truth
        reject = (tl.load(A + p) != tl.load(A + p + N * D)) | (tl.load(INIT + p) != 0.0)
        bad += ((~(tl.abs(truth) < float("inf"))) | reject).to(tl.int32)
    net = tl.zeros((128,), tl.float64)
    for r in range(N):
        p = r * D + col
        orig = tl.load(STOCK + p)
        truth = tl.load(T + p)
        alt = (2.0 * truth - orig.to(tl.float64)).to(tl.float32).to(tl.bfloat16)
        bits = orig.to(tl.uint16, bitcast=True).to(tl.int32)
        other = alt.to(tl.uint16, bitcast=True).to(tl.int32)
        adjacent = (tl.abs(bits - other) == 1) & ((bits >> 7) == (other >> 7))
        half = orig.to(tl.float64) + alt.to(tl.float64) == 2.0 * truth
        allowed = (tl.load(F + p) >= 4) & (tl.load(A + p) == orig)
        asc = (tl.load(A + p + 2 * N * D) == alt) | (tl.load(A + p + 4 * N * D) == alt)
        desc = (tl.load(A + p + 3 * N * D) == alt) | (tl.load(A + p + 5 * N * D) == alt)
        delta = alt.to(tl.float64) - orig.to(tl.float64)
        take = (
            allowed
            & adjacent
            & half
            & (asc | desc)
            & (tl.abs(base + delta) < tl.abs(base))
        )
        net += tl.where(take, delta, 0.0)
        tl.store(OUT + p, tl.where(take, alt, orig))
    reduce = tl.abs(base + net) < tl.abs(base)
    test = base + tl.where(reduce, net, 0.0)
    for r in range(N):
        p = r * D + col
        tl.store(OUT + p, tl.load(STOCK + p), mask=~reduce)
    ptr = STATS + band * 7
    tl.store(ptr, tl.sum(bad, 0).to(tl.float64))
    tl.store(ptr + 1, tl.sum(base, 0))
    tl.store(ptr + 2, tl.sum(active, 0))
    tl.store(ptr + 3, tl.sum(test, 0))
    tl.store(ptr + 4, tl.sum(base * base, 0))
    tl.store(ptr + 5, tl.sum(active * active, 0))
    tl.store(ptr + 6, tl.sum(test * test, 0))


@triton.jit
def _compare(STATS, FLAG, NUM: tl.constexpr):
    i = tl.arange(0, 128)
    bad = tl.sum(tl.load(STATS + 7 * i, i < NUM, 0.0), 0)
    base = tl.sum(tl.load(STATS + 7 * i + 1, i < NUM, 0.0), 0)
    main = tl.sum(tl.load(STATS + 7 * i + 2, i < NUM, 0.0), 0)
    alt = tl.sum(tl.load(STATS + 7 * i + 3, i < NUM, 0.0), 0)
    b = tl.sum(tl.load(STATS + 7 * i + 4, i < NUM, 0.0), 0)
    m = tl.sum(tl.load(STATS + 7 * i + 5, i < NUM, 0.0), 0)
    a = tl.sum(tl.load(STATS + 7 * i + 6, i < NUM, 0.0), 0)
    raised = (tl.abs(main) > tl.abs(base)) & (m > b)
    lower = (tl.abs(alt) < tl.abs(base)) & (a < b)
    tl.store(
        FLAG,
        (
            (bad == 0.0)
            & raised
            & lower
            & (m < float("inf"))
            & (tl.abs(main) < float("inf"))
        ).to(tl.int32),
    )


class Compete:
    def __init__(self, base):
        self.base = base

    def __getitem__(self, grid):
        def run(x, idx, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if (
                d < 256
                or d % 128
                or d > 16384
                or common != 1
                or m < 3
                or n * d * 40 > 128 * 1024**2
            ):
                return Cross(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            current = torch.empty_like(x)
            result = Cross(Observe(self.base, current))[grid](
                x, idx, s, bounds, *args, **kw
            )
            a = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            t = torch.empty_like(x, dtype=torch.float64)
            f = torch.empty_like(x, dtype=torch.int32)
            _propose[(n, d // 128, 10)](init, idx, s, bounds, a, t, *args, **kw)
            _support[(n, d // 128)](init, idx, s, bounds, f, m, n, d, stride, **kw)
            candidate = torch.empty_like(x)
            stats = torch.empty((d // 128, 7), device=x.device, dtype=torch.float64)
            approve = torch.empty((1,), device=x.device, dtype=torch.int32)
            _score[(d // 128,)](init, current, x, a, f, t, candidate, stats, n, d, **kw)
            _compare[(1,)](stats, approve, d // 128, **kw)
            _assign[(n * d // 128,)](x, candidate, approve, **kw)
            return result

        return run
