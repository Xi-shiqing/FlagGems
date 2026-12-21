"""Jackknife test for deciding between two BF16 addition orders.

The candidate competes with the incumbent only after enforcing the same
column error and peak protections as before. It must still decrease total
squared error after removing any one scalar observation.
"""

import torch
import triton
import triton.language as tl

from .drift_guard20 import _ceiling, _confirm, _group, _posterior, _project
from .shieldtie20 import Observe, _assign
from .stripes20 import _propose
from .tie_sign20 import SignGuard


@triton.jit
def _single_gain(Exact, Offer, Current, High, N: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    c = b * 128 + tl.arange(0, 128)
    high = tl.zeros((128,), tl.float64)
    for row in range(N):
        off = c + row * D
        t = tl.load(Exact + off)
        u = tl.load(Current + off).to(tl.float64) - t
        v = tl.load(Offer + off).to(tl.float64) - t
        high = tl.maximum(high, u * u - v * v)
    tl.store(High + b, tl.max(high, 0))


@triton.jit
def _choose(Stat, High, Flag, B: tl.constexpr):
    i = tl.arange(0, 128)
    a = tl.sum(tl.load(Stat + i * 8, i < B, 0.0), 0)
    b = tl.sum(tl.load(Stat + i * 8 + 1, i < B, 0.0), 0)
    p = tl.abs(tl.sum(tl.load(Stat + i * 8 + 2, i < B, 0.0), 0))
    q = tl.abs(tl.sum(tl.load(Stat + i * 8 + 3, i < B, 0.0), 0))
    u = tl.sum(tl.load(Stat + i * 8 + 4, i < B, 0.0), 0)
    v = tl.sum(tl.load(Stat + i * 8 + 5, i < B, 0.0), 0)
    x = tl.max(tl.load(Stat + i * 8 + 6, i < B, 0.0), 0)
    y = tl.max(tl.load(Stat + i * 8 + 7, i < B, 0.0), 0)
    largest = tl.max(tl.load(High + i, i < B, 0.0), 0)
    # Safety margin for FP64 reduction order, below 1.46e-11 of the loss.
    accept = (
        (a + largest + b / 68719476736.0 < b)
        & (p < q)
        & (u < v)
        & (x <= y)
        & (b < float("inf"))
    )
    tl.store(Flag, accept.to(tl.int32))


class StableGuard:
    def __init__(self, base, record=None):
        self.base, self.record = base, record

    def __getitem__(self, grid):
        def run(x, idx, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if (
                d < 256
                or d % 128
                or d > 16384
                or common != 1
                or m < 3
                or n * d * 192 > 128 * 1024**2
            ):
                return SignGuard(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            stock = torch.empty_like(x)
            res = SignGuard(Observe(self.base, stock))[grid](
                x, idx, s, bounds, *args, **kw
            )
            empty = lambda shape, dt: torch.empty(shape, dtype=dt, device=x.device)
            exact = empty((n, d), torch.float64)
            alt = torch.empty_like(x)
            _propose[(n, d // 128, 1)](init, idx, s, bounds, alt, exact, *args, **kw)
            slots = torch.zeros((12, n, d), dtype=torch.int32, device=x.device)
            meta = empty((n, d), torch.int32)
            _group[(n, d // 128)](
                init, idx, s, bounds, slots, meta, m, n, d, stride, **kw
            )
            prob = empty((n, d), torch.float64)
            _posterior[(n * d // 128,)](
                s, slots, meta, stock, prob, alt, n * d, 128, **kw
            )
            ceiling = empty((d,), torch.float64)
            _ceiling[(d // 128,)](stock, exact, ceiling, n, d, **kw)
            offer = torch.empty_like(x)
            _project[(n, d // 128)](stock, exact, ceiling, prob, alt, offer, n, d, **kw)
            stat = empty((d // 128, 8), torch.float64)
            flag = empty((1,), torch.int32)
            _confirm[(d // 128,)](stock, exact, offer, x, stat, n, d, **kw)
            high = empty((d // 128,), torch.float64)
            _single_gain[(d // 128,)](exact, offer, x, high, n, d, **kw)
            _choose[(1,)](stat, high, flag, d // 128, **kw)
            if self.record is not None:
                self.record.extend((meta, prob, alt, offer, stat, high, flag))
            _assign[(n * d // 128,)](x, offer, flag, **kw)
            return res

        return run
