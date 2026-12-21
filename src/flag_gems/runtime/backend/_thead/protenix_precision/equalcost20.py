"""Choose between exact-midpoint residual balancing and a conservative pair.

If the prior solver affected only equal-distance ties, there is no local
squared-error gain. Replace that proposal only if the unique exchange
reduces the squared error by more than the norm squared of the exchange
itself and reduces the combined squared error plus squared net residual.
For the exchange, every feature sum is conserved. A veto from the tie
solver keeps the original ordered reduction.
"""

import torch
import triton
import triton.language as tl

from .biasguard20 import _candidate
from .equalrow20 import _support
from .exchange20 import _rank, _unit
from .limited20 import Limited
from .shieldtie20 import Observe, _assign
from .stripes20 import _propose


@triton.jit
def _comparison(Z, X, Y, T, S, N: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    i = b * 128 + tl.arange(0, 128)
    old = tl.zeros((128,), tl.float64)
    tie = tl.zeros((128,), tl.float64)
    amt = tl.zeros((128,), tl.float64)
    gain = tl.zeros((128,), tl.float64)
    mass = tl.zeros((128,), tl.float64)
    incompatible = tl.zeros((128,), tl.int32)
    changed = tl.zeros((128,), tl.int32)
    for r in range(N):
        p = r * D + i
        t = tl.load(T + p)
        z = tl.load(Z + p).to(tl.float64)
        x = tl.load(X + p).to(tl.float64)
        y = tl.load(Y + p).to(tl.float64)
        d = y - z
        old += z - t
        tie += x - t
        amt += d
        gain -= d * (2.0 * (z - t) + d)
        mass += d * d
        incompatible += (
            (tl.abs(z - t) != tl.abs(x - t)) | (~(tl.abs(y - t) <= tl.abs(z - t)))
        ).to(tl.int32)
        changed += (x != z).to(tl.int32)
    tl.store(S + 6 * b, tl.sum(old, 0))
    tl.store(S + 6 * b + 1, tl.sum(tie, 0))
    tl.store(S + 6 * b + 2, tl.sum(gain, 0))
    tl.store(S + 6 * b + 3, tl.sum(mass, 0))
    tl.store(
        S + 6 * b + 4,
        tl.sum(incompatible + (amt != 0.0).to(tl.int32), 0).to(tl.float64),
    )
    tl.store(S + 6 * b + 5, tl.sum(changed, 0).to(tl.float64))


@triton.jit
def _prefer(S, F, P: tl.constexpr):
    i = tl.arange(0, 128)
    m = i < P
    a = tl.sum(tl.load(S + 6 * i, m, 0.0), 0)
    b = tl.sum(tl.load(S + 6 * i + 1, m, 0.0), 0)
    g = tl.sum(tl.load(S + 6 * i + 2, m, 0.0), 0)
    cost = tl.sum(tl.load(S + 6 * i + 3, m, 0.0), 0)
    bad = tl.sum(tl.load(S + 6 * i + 4, m, 0.0), 0)
    changes = tl.sum(tl.load(S + 6 * i + 5, m, 0.0), 0)
    use = (bad == 0.0) & (changes > 0.0) & (g > cost) & (g < float("inf"))
    use = use & (g + b * b > a * a) & (tl.abs(b) < float("inf"))
    tl.store(F, use.to(tl.int32))


class EqualCost:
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
                return Limited(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            fixed = torch.empty_like(x)
            res = Limited(Observe(self.base, fixed))[grid](
                x, idx, s, bounds, *args, **kw
            )
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            support = torch.empty_like(x, dtype=torch.int32)
            _propose[(n, d // 128, 10)](init, idx, s, bounds, part, exact, *args, **kw)
            _support[(n, d // 128)](
                init, idx, s, bounds, support, m, n, d, stride, **kw
            )
            alt = torch.empty_like(x)
            gain = torch.empty_like(exact)
            offer = fixed.clone()
            _candidate[(n * d // 128,)](
                fixed, fixed, part, exact, support, alt, gain, n * d, **kw
            )
            _rank[(n, d // 128)](fixed, alt, gain, support, n, d, **kw)
            _unit[(n, d // 128)](fixed, alt, support, offer, n, d, **kw)
            stats = torch.empty((d // 128, 6), device=x.device, dtype=torch.float64)
            flag = torch.empty((1,), device=x.device, dtype=torch.int32)
            _comparison[(d // 128,)](fixed, x, offer, exact, stats, n, d, **kw)
            _prefer[(1,)](stats, flag, d // 128, **kw)
            _assign[(n * d // 128,)](x, offer, flag, **kw)
            return res

        return run
