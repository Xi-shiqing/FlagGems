"""Choose the ordered result if a pure tie correction harms more columns than it helps.

Compare absolute signed column residuals, measuring direction independently of
range. Any reduction of the per-element absolute error retains the original
solver's decision. Veto an increased absolute error even on a single output.
Only the current operands and candidate results enter the test.
"""

import torch
import triton
import triton.language as tl

from .equalcost20 import EqualCost
from .shieldtie20 import Observe, _assign
from .stripes20 import _propose


@triton.jit
def _signs(Z, Y, EXACT, S, N: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    i = b * 128 + tl.arange(0, 128)
    p = tl.zeros((128,), tl.float64)
    q = tl.zeros((128,), tl.float64)
    better = tl.zeros((128,), tl.int32)
    invalid = tl.zeros((128,), tl.int32)
    for r in range(N):
        t = tl.load(EXACT + r * D + i)
        a = tl.load(Z + r * D + i).to(tl.float64) - t
        e = tl.load(Y + r * D + i).to(tl.float64) - t
        p += a
        q += e
        better += (tl.abs(e) < tl.abs(a)).to(tl.int32)
        invalid += (~((tl.abs(e) <= tl.abs(a)) & (tl.abs(a) < float("inf")))).to(
            tl.int32
        )
    vote = (tl.abs(q) < tl.abs(p)).to(tl.int32) - (tl.abs(q) > tl.abs(p)).to(tl.int32)
    tl.store(S + 3 * b, tl.sum(better, 0))
    tl.store(S + 3 * b + 1, tl.sum(invalid, 0))
    tl.store(S + 3 * b + 2, tl.sum(vote, 0))


@triton.jit
def _veto(S, F, B: tl.constexpr):
    i = tl.arange(0, 128)
    b = tl.sum(tl.load(S + 3 * i, i < B, 0), 0)
    x = tl.sum(tl.load(S + 3 * i + 1, i < B, 0), 0)
    v = tl.sum(tl.load(S + 3 * i + 2, i < B, 0), 0)
    tl.store(F, ((x > 0) | ((b == 0) & (v < 0))).to(tl.int32))


class SignGuard:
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
                or n * d * 192 > 128 * 1024**2
            ):
                return EqualCost(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            stock = torch.empty_like(x)
            result = EqualCost(Observe(self.base, stock))[grid](
                x, idx, s, bounds, *args, **kw
            )
            exact = torch.empty_like(x, dtype=torch.float64)
            # Mode zero computes the sum in FP64 in the same pass as the ordered reduction.
            scratch = torch.empty_like(x)
            _propose[(n, d // 128, 1)](
                init, idx, s, bounds, scratch, exact, *args, **kw
            )
            counts = torch.empty((d // 128, 3), dtype=torch.int32, device=x.device)
            flag = torch.empty((1,), dtype=torch.int32, device=x.device)
            _signs[(d // 128,)](stock, x, exact, counts, n, d, **kw)
            _veto[(1,)](counts, flag, d // 128, **kw)
            _assign[(n * d // 128,)](x, stock, flag, **kw)
            return result

        return run
