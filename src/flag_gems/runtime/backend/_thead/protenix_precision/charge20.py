"""Limit common-mode drift when correcting BF16 scatter-add.

A lane can change only to an adjacent BF16 number produced by a legal
accumulation order, and only if it moves strictly toward the FP64 sum.
Each proposal additionally pays for its change to the sum of the output.
This avoids exchanging a small L2 gain for a coherent rounding shift.
No bookkeeping persists between invocations.
"""

import torch
import triton
import triton.language as tl

from .delay20 import _decide, _move
from .perm20 import _evaluate, _pack


@triton.jit
def _cost(X, P, T, F, E):
    tile = tl.program_id(0)
    p = tile * 128 + tl.arange(0, 128)
    flag = tl.load(F + p)
    live = (flag & (256 | 2048)) != 0
    old = tl.load(X + p, mask=live, other=0.0).to(tl.float64)
    new = tl.load(P + p, mask=live, other=0.0).to(tl.float64)
    ref = tl.load(T + p, mask=live, other=0.0)
    change = new - old
    gain = change * (2.0 * (ref - old) - change)
    expand = (flag & 256) != 0
    narrow = (flag & 2048) != 0
    tl.store(E + tile * 4, tl.sum(tl.where(expand, gain, 0.0), 0))
    tl.store(E + tile * 4 + 1, tl.sum(tl.where(expand, change, 0.0), 0))
    tl.store(E + tile * 4 + 2, tl.sum(tl.where(narrow, gain, 0.0), 0))
    tl.store(E + tile * 4 + 3, tl.sum(tl.where(narrow, change, 0.0), 0))


@triton.jit
def _minimize(E, DEC, TILES: tl.constexpr):
    i = tl.arange(0, 128)
    a = tl.zeros((128,), tl.float64)
    b = tl.zeros((128,), tl.float64)
    c = tl.zeros((128,), tl.float64)
    d = tl.zeros((128,), tl.float64)
    for j in range(tl.cdiv(TILES, 128)):
        t = j * 128 + i
        a += tl.load(E + t * 4, mask=t < TILES, other=0.0)
        b += tl.load(E + t * 4 + 1, mask=t < TILES, other=0.0)
        c += tl.load(E + t * 4 + 2, mask=t < TILES, other=0.0)
        d += tl.load(E + t * 4 + 3, mask=t < TILES, other=0.0)
    ga = tl.sum(a, 0)
    da = tl.sum(b, 0)
    gb = tl.sum(c, 0)
    db = tl.sum(d, 0)
    va = ga - da * da
    vb = gb - db * db
    goodA = (va > 0.0) & (ga < float("inf"))
    goodB = (vb > 0.0) & (gb < float("inf"))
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


@triton.jit
def _apply(X, P, F, DEC, J: tl.constexpr):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    v = tl.load(DEC + J)
    active = (tl.load(F + p) & v) != 0
    tl.store(X + p, tl.load(P + p, mask=active, other=0.0), mask=active)


class Conserved:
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
            energy = torch.empty((tiles, 4), device=x.device, dtype=torch.float64)
            decision = torch.empty((4,), device=x.device, dtype=torch.int32)
            _cost[(tiles,)](x, picked, exact, flags, energy, **kw)
            _minimize[(1,)](energy, decision, tiles, **kw)

            def select(z, j):
                _apply[(tiles,)](z, picked, flags, decision, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(4)])
            if self.method >= 0:
                select(x, self.method)

        return apply
