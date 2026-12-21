"""BF16 error compensation by equal, opposite representable steps.

Inside one channel and signed binade the steps are identical in
magnitude. Rank moves in each direction by their squared-error gains.
Only a whole class of equal gains can be selected. A uniquely sized
unit exchange is accepted iff the two sets of attainable positive
prefix lengths intersect in {1}. This never uses an address as a
tie-breaker.
"""

import torch
import triton
import triton.language as tl

from .biasguard20 import _candidate
from .equalrow20 import _support
from .limited20 import Limited
from .shieldtie20 import Observe
from .stripes20 import _propose


@triton.jit
def _rank(X, A, G, R, N: tl.constexpr, D: tl.constexpr):
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    p = tl.program_id(0) * D + j
    target = tl.load(A + p)
    base = tl.load(X + p)
    g = tl.load(G + p)
    through = tl.zeros((128,), tl.int32)
    if tl.sum((g > 0.0).to(tl.int32), 0) > 0:
        delta = target.to(tl.float64) - base.to(tl.float64)
        code = base.to(tl.uint16, bitcast=True).to(tl.int32) >> 7
        for i in range(N):
            k = i * D + j
            x = tl.load(X + k)
            binid = x.to(tl.uint16, bitcast=True).to(tl.int32) >> 7
            step = tl.load(A + k).to(tl.float64) - x.to(tl.float64)
            ok = (g > 0.0) & (binid == code) & (step == delta) & (tl.load(G + k) >= g)
            through += ok.to(tl.int32)
    tl.store(R + p, through)


@triton.jit
def _unit(X, A, R, Y, N: tl.constexpr, D: tl.constexpr):
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    p = tl.program_id(0) * D + j
    first = tl.load(R + p) == 1
    if tl.sum(first.to(tl.int32), 0) > 0:
        base = tl.load(X + p)
        target = tl.load(A + p)
        code = base.to(tl.uint16, bitcast=True).to(tl.int32) >> 7
        take = first
        # Scan complete ranks in 30-bit words, with no cardinality cutoff.
        more = tl.sum(first.to(tl.int32), 0)
        lo = tl.program_id(0) * 0
        while more > 0:
            pos = tl.zeros((128,), tl.int32)
            neg = tl.zeros((128,), tl.int32)
            tail = tl.zeros((128,), tl.int32)
            for i in range(N):
                k = i * D + j
                x = tl.load(X + k)
                match = (x.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) == code
                rank = tl.load(R + k) - lo
                valid = match & first & (rank > 0) & (rank <= 30)
                up = tl.load(A + k).to(tl.float32) > x.to(tl.float32)
                bit = 1 << tl.where(valid, rank - 1, 0)
                pos = pos | tl.where(valid & up, bit, 0)
                neg = neg | tl.where(valid & (~up), bit, 0)
                tail += (first & match & (rank > 30)).to(tl.int32)
            take = take & ((pos & neg) == tl.where(lo == 0, 1, 0))
            more = tl.sum(tail, 0)
            lo += 30
        tl.store(Y + p, tl.where(take, target, base))


class Exchange:
    def __init__(self, base, add=False):
        self.base = base
        self.add = add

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
                op = Limited(self.base) if self.add else self.base
                return op[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            fixed = torch.empty_like(x)
            op = Observe(self.base, fixed)
            if self.add:
                op = Limited(op)
            res = op[grid](x, idx, s, bounds, *args, **kw)
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            support = torch.empty_like(x, dtype=torch.int32)
            _propose[(n, d // 128, 10)](init, idx, s, bounds, part, exact, *args, **kw)
            _support[(n, d // 128)](
                init, idx, s, bounds, support, m, n, d, stride, **kw
            )
            alt = torch.empty_like(x)
            gain = torch.empty_like(exact)
            _candidate[(n * d // 128,)](
                x, fixed, part, exact, support, alt, gain, n * d, **kw
            )
            _rank[(n, d // 128)](x, alt, gain, support, n, d, **kw)
            before = x.clone()
            _unit[(n, d // 128)](before, alt, support, x, n, d, **kw)
            return res

        return run
