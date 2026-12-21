"""Correct BF16 scatter rounding while controlling error of the sum.

For a legal correction c relative to the original scatter and a residual r
(original minus FP64 sum), minimize
    ||r+c||^2 + sum(r+c)^2 + sum(c)^2.
The zero correction competes on equal terms. The second term also checks the
scalar reduction of the output. The last discourages a coherent shift. Every
moved lane must separately reduce its distance to the FP64 sum, by changing
the BF16 value by just one spacing. No state survives the operator.
"""

import torch
import triton
import triton.language as tl

from .charge20 import _apply
from .delay20 import _decide, _move
from .judged20 import _truth
from .perm20 import _evaluate, _pack


@triton.jit
def _cost(X, P, T, F, E):
    tile = tl.program_id(0)
    p = tile * 128 + tl.arange(0, 128)
    flag = tl.load(F + p)
    live = (flag & (256 | 2048)) != 0
    old = tl.load(X + p).to(tl.float64)
    new = tl.load(P + p, mask=live, other=0.0).to(tl.float64)
    ref = tl.load(T + p)
    change = tl.where(live, new - old, 0.0)
    gain = change * (2.0 * (ref - old) - change)
    expand = (flag & 256) != 0
    narrow = (flag & 2048) != 0
    tl.store(E + tile * 5, tl.sum(tl.where(expand, gain, 0.0), 0))
    tl.store(E + tile * 5 + 1, tl.sum(tl.where(expand, change, 0.0), 0))
    tl.store(E + tile * 5 + 2, tl.sum(tl.where(narrow, gain, 0.0), 0))
    tl.store(E + tile * 5 + 3, tl.sum(tl.where(narrow, change, 0.0), 0))
    tl.store(E + tile * 5 + 4, tl.sum(old - ref, 0))


@triton.jit
def _minimize(E, DEC, TILES: tl.constexpr):
    i = tl.arange(0, 128)
    a = tl.zeros((128,), tl.float64)
    b = tl.zeros((128,), tl.float64)
    c = tl.zeros((128,), tl.float64)
    d = tl.zeros((128,), tl.float64)
    residual = tl.zeros((128,), tl.float64)
    for j in range(tl.cdiv(TILES, 128)):
        t = j * 128 + i
        a += tl.load(E + t * 5, mask=t < TILES, other=0.0)
        b += tl.load(E + t * 5 + 1, mask=t < TILES, other=0.0)
        c += tl.load(E + t * 5 + 2, mask=t < TILES, other=0.0)
        d += tl.load(E + t * 5 + 3, mask=t < TILES, other=0.0)
        residual += tl.load(E + t * 5 + 4, mask=t < TILES, other=0.0)
    r = tl.sum(residual, 0)
    ga = tl.sum(a, 0)
    da = tl.sum(b, 0)
    gb = tl.sum(c, 0)
    db = tl.sum(d, 0)
    va = ga - 2.0 * da * (r + da)
    vb = gb - 2.0 * db * (r + db)
    goodA = (va > 0.0) & (ga < float("inf")) & (tl.abs(r) < float("inf"))
    goodB = (vb > 0.0) & (gb < float("inf")) & (tl.abs(r) < float("inf"))
    first = tl.where(goodA, 256, 0)
    second = tl.where(goodB, 2048, 0)
    margin = tl.where(goodA & ((~goodB) | (va > vb)), first, second)
    # A correction is self-consistent when both order estimates have
    # non-negative margin. Accept a tie on zero only for an empty proposal.
    reliable = tl.where((goodA | (ga == 0.0)) & (goodB | (gb == 0.0)), margin, 0)
    tl.store(DEC, first)
    tl.store(DEC + 1, second)
    tl.store(DEC + 2, margin)
    tl.store(DEC + 3, reliable)


class Fidelity:
    def __init__(self, base, method, record=None):
        self.base, self.method, self.record = base, method, record

    def __getitem__(self, grid):
        def apply(x, i, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if (
                d < 256
                or d % 128
                or common != 1
                or m < 2
                or n * d * 192 > 128 * 1024**2
            ):
                return self.base[grid](x, i, s, bounds, *args, **kw)
            v = torch.empty((24, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            codes = torch.empty_like(x, dtype=torch.int32)
            flags = torch.empty_like(codes)
            picked = torch.empty_like(x)
            loss = torch.empty_like(exact)
            truth = torch.empty_like(exact)
            _truth[(n, d // 128)](x, i, s, bounds, truth, m, n, d, stride, **kw)
            _pack[(n, d // 128)](
                x, i, s, bounds, v, exact, codes, m, n, d, stride, groups, inv, **kw
            )
            self.base[grid](x, i, s, bounds, *args, **kw)
            _evaluate[(n * d // 16,)](
                x, v, exact, codes, picked, flags, loss, n * d, 16, **kw
            )
            gains = torch.empty((8, n, d), device=x.device, dtype=torch.float64)
            votes = torch.empty((8, n, d), device=x.device, dtype=torch.int32)
            _move[(n * d // 16, 8)](
                x, v, codes, picked, flags, gains, votes, n * d, 16, **kw
            )
            _decide[(n * d // 128,)](
                x, exact, codes, picked, flags, gains, votes, n * d, **kw
            )
            tiles = n * d // 128
            energy = torch.empty((tiles, 5), device=x.device, dtype=torch.float64)
            decision = torch.empty((4,), device=x.device, dtype=torch.int32)
            _cost[(tiles,)](x, picked, truth, flags, energy, **kw)
            _minimize[(1,)](energy, decision, tiles, **kw)

            def select(z, j):
                _apply[(tiles,)](z, picked, flags, decision, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(4)])
            if self.method >= 0:
                select(x, self.method)

        return apply
