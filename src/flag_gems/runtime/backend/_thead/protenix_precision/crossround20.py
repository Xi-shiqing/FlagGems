"""BF16 scatter correction with mutually exclusive row and channel passes.

Strictly closer outputs always have priority. Exact ties may be resolved
by a row pass with cancellation across channels, otherwise by a three-
term channel pass that also reduces the overall residual. A new pass is
never applied over an already changed output tensor.
"""

import torch
import triton
import triton.language as tl

from .midchannel20 import _reverse
from .midchannel20 import _test as _channel_round
from .shieldtie20 import Observe, Shield, _assign
from .stripes20 import _propose


@triton.jit
def _metric(ACTUAL, PRIOR, CANDIDATE, TRUTH, STATS, N: tl.constexpr, D: tl.constexpr):
    col = tl.program_id(0) * 128 + tl.arange(0, 128)
    touched = tl.zeros((128,), tl.int32)
    norm = tl.zeros((128,), tl.float64)
    bias = tl.zeros((128,), tl.float64)
    shift = tl.zeros((128,), tl.float64)
    for row in range(N):
        p = row * D + col
        orig = tl.load(ACTUAL + p)
        base = tl.load(PRIOR + p)
        new = tl.load(CANDIDATE + p)
        truth = tl.load(TRUTH + p)
        touched += (orig != base).to(tl.int32)
        delta = new.to(tl.float64) - base.to(tl.float64)
        shift += delta
        bias += base.to(tl.float64) - truth
        norm += delta * delta
    i = 5 * tl.program_id(0)
    tl.store(STATS + i, tl.sum(touched, 0).to(tl.float64))
    tl.store(STATS + i + 1, tl.sum(norm, 0))
    tl.store(STATS + i + 2, tl.sum(shift * shift, 0))
    tl.store(STATS + i + 3, tl.sum(shift, 0))
    tl.store(STATS + i + 4, tl.sum(bias, 0))


@triton.jit
def _approve(STATS, KEEP, T: tl.constexpr):
    i = tl.arange(0, 128)
    changed = tl.sum(tl.load(STATS + 5 * i, i < T, 0.0), 0)
    elements = tl.sum(tl.load(STATS + 5 * i + 1, i < T, 0.0), 0)
    columns = tl.sum(tl.load(STATS + 5 * i + 2, i < T, 0.0), 0)
    shift = tl.sum(tl.load(STATS + 5 * i + 3, i < T, 0.0), 0)
    previous = tl.sum(tl.load(STATS + 5 * i + 4, i < T, 0.0), 0)
    ok = (changed == 0.0) & (elements < float("inf")) & (columns <= elements)
    cancel = shift * shift < elements
    improve = tl.abs(previous + shift) < tl.abs(previous)
    tl.store(KEEP, (ok & cancel & improve).to(tl.int32))


class Cross:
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
                return Shield(self.base)[grid](x, idx, s, bounds, *args, **kw)
            a = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            t = torch.empty_like(x, dtype=torch.float64)
            f = torch.empty_like(x, dtype=torch.int32)
            reverse = torch.empty_like(x)
            current = torch.empty_like(x)
            _propose[(n, d // 128, 10)](x, idx, s, bounds, a, t, *args, **kw)
            _reverse[(n, d // 128)](
                x, idx, s, bounds, reverse, f, m, n, d, stride, groups, **kw
            )
            op = Shield(Observe(self.base, current))
            result = op[grid](x, idx, s, bounds, *args, **kw)
            proposal = x.clone()
            _channel_round[(d // 8,)](
                proposal, a[0], reverse, f, t, a, n, d, 16, 8, 0, **kw
            )
            stats = torch.empty((d // 128, 5), device=x.device, dtype=torch.float64)
            keep = torch.empty((1,), device=x.device, dtype=torch.int32)
            _metric[(d // 128,)](current, x, proposal, t, stats, n, d, **kw)
            _approve[(1,)](stats, keep, d // 128, **kw)
            _assign[(n * d // 128,)](x, proposal, keep, **kw)
            return result

        return run
