"""BF16 exact-midpoint feedback guarded against coherent column drift.

A row may reduce its signed residual only through equally near BF16
neighbours attainable by a neighbouring issue order. Retain previous
strict improvements as a unit. Require the combined squared changes in
per-column and full sums to be less than the elementwise change energy.
All decisions use the current operands only.
"""

import torch
import triton
import triton.language as tl

from .equalrow20 import Clear, Observe, _balance, _propose, _support
from .pairedscatter20 import Paired


@triton.jit
def _channel_cost(STOCK, BASE, PROPOSAL, STATS, N: tl.constexpr, D: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    power = tl.zeros((128,), tl.float64)
    change = tl.zeros((128,), tl.float64)
    used = tl.zeros((128,), tl.int32)
    for row in range(N):
        p = row * D + i
        start = tl.load(STOCK + p)
        x = tl.load(BASE + p)
        y = tl.load(PROPOSAL + p)
        used += ((start != x) | (x != x) | (y != y)).to(tl.int32)
        diff = y.to(tl.float64) - x.to(tl.float64)
        change += diff
        power += diff * diff
    b = tl.program_id(0) * 4
    tl.store(STATS + b, tl.sum(power, 0))
    tl.store(STATS + b + 1, tl.sum(change * change, 0))
    tl.store(STATS + b + 2, tl.sum(change, 0))
    tl.store(STATS + b + 3, tl.sum(used, 0).to(tl.float64))


@triton.jit
def _test(STATS, APPLY, P: tl.constexpr):
    j = tl.arange(0, 128)
    a = tl.load(STATS + 4 * j, mask=j < P, other=0.0)
    b = tl.load(STATS + 4 * j + 1, mask=j < P, other=0.0)
    c = tl.load(STATS + 4 * j + 2, mask=j < P, other=0.0)
    d = tl.load(STATS + 4 * j + 3, mask=j < P, other=0.0)
    raw = tl.sum(a, 0)
    net = tl.sum(c, 0)
    ok = (tl.sum(b, 0) + net * net < raw) & (tl.sum(d, 0) == 0.0) & (raw < float("inf"))
    tl.store(APPLY, ok.to(tl.int32))


@triton.jit
def _assign(X, Y, APPLY):
    if tl.load(APPLY) != 0:
        offsets = tl.program_id(0) * 128 + tl.arange(0, 128)
        tl.store(X + offsets, tl.load(Y + offsets))


class Shield:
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
                return Clear(Paired(self.base, 2), 2)[grid](
                    x, idx, s, bounds, *args, **kw
                )
            a = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            t = torch.empty_like(x, dtype=torch.float64)
            f = torch.empty_like(x, dtype=torch.int32)
            y = torch.empty_like(x)
            current = torch.empty_like(x)
            _propose[(n, d // 128, 10)](x, idx, s, bounds, a, t, *args, **kw)
            _support[(n, d // 128)](x, idx, s, bounds, f, m, n, d, stride, **kw)
            op = Clear(Paired(Observe(self.base, current), 2), 2)
            result = op[grid](x, idx, s, bounds, *args, **kw)
            proposal = x.clone()
            _balance[(n,)](proposal, current, a, f, y, t, n, d, 0, **kw)
            stats = torch.empty((d // 128, 4), device=x.device, dtype=torch.float64)
            keep = torch.empty((1,), device=x.device, dtype=torch.int32)
            _channel_cost[(d // 128,)](current, x, proposal, stats, n, d, **kw)
            _test[(1,)](stats, keep, d // 128, **kw)
            _assign[(n * d // 128,)](x, proposal, keep, **kw)
            return result

        return run
