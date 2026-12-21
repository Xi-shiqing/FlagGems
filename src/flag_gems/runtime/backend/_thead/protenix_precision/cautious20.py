"""Use the original BF16 reduction if two beneficial proposals disagree
on whether channel-wise conservation should be maintained.
"""

from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import pairedscatter20
from .compete20 import Compete
from .shieldtie20 import Observe, _assign


@triton.jit
def _conflicting(DEC, CONFLICT, RETAIN):
    prior = tl.load(DEC + 2)
    a = tl.load(DEC)
    b = tl.load(DEC + 1)
    neutral_a = (a != 0) & (tl.load(CONFLICT) == 0)
    neutral_b = (b != 0) & (tl.load(CONFLICT + 1) == 0)
    bad = ((prior == a) & (~neutral_a) & neutral_b) | (
        (prior == b) & (~neutral_b) & neutral_a
    )
    tl.store(RETAIN, ((prior != 0) & bad).to(tl.int32))


class _Agreement:
    def __init__(self, decide, retain):
        self.decide = decide
        self.retain = retain

    def __getitem__(self, grid):
        def run(e, dec, conflict, tiles, **kw):
            self.decide[grid](e, dec, conflict, tiles, **kw)
            _conflicting[(1,)](dec, conflict, self.retain, **kw)

        return run


class Cautious:
    def __init__(self, base):
        self.base = base

    def __getitem__(self, grid):
        def call(x, i, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = (x, i, s, bounds, m, n, d, stride, groups, step, common, inv)
            if (
                d < 256
                or d % 128
                or common != 1
                or m < 3
                or n * d * 192 > 128 * 1024**2
            ):
                return Compete(self.base)[grid](*args, **kw)
            original = torch.empty_like(x)
            veto = torch.zeros((1,), device=x.device, dtype=torch.int32)
            mod = _Agreement(pairedscatter20._minimize, veto)
            with patch.object(pairedscatter20, "_minimize", mod):
                result = Compete(Observe(self.base, original))[grid](*args, **kw)
            _assign[(n * d // 128,)](x, original, veto, **kw)
            return result

        return call
