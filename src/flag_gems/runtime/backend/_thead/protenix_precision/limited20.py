"""Split the change-energy budget equally between two aggregate tests.

A vector of independent zero-mean rounding changes has aggregate
expected squared drift equal to its own squared norm. The row feedback
is allowed to use less than half of that norm on each of channel and
tensor sums. The tighter test applies only to equal-distance exchanges.
"""

from unittest.mock import patch

import triton
import triton.language as tl

from . import shieldtie20
from .cautious20 import Cautious


@triton.jit
def _separate(STATS, APPLY, P: tl.constexpr):
    j = tl.arange(0, 128)
    a = tl.load(STATS + 4 * j, mask=j < P, other=0.0)
    b = tl.load(STATS + 4 * j + 1, mask=j < P, other=0.0)
    c = tl.load(STATS + 4 * j + 2, mask=j < P, other=0.0)
    d = tl.load(STATS + 4 * j + 3, mask=j < P, other=0.0)
    raw = tl.sum(a, 0)
    net = tl.sum(c, 0)
    ok = (
        (2.0 * tl.sum(b, 0) < raw)
        & (2.0 * net * net < raw)
        & (tl.sum(d, 0) == 0.0)
        & (raw < float("inf"))
    )
    tl.store(APPLY, ok.to(tl.int32))


class Limited:
    def __init__(self, base):
        self.base = base

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            with patch.object(shieldtie20, "_test", _separate):
                return Cautious(self.base)[grid](*args, **kwargs)

        return run
