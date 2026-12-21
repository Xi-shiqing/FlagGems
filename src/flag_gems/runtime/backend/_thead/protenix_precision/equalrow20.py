"""Resolve BF16 midpoint ambiguity by reducing signed residual per row.

The old and new BF16 values must bracket the FP64 center and be adjacent
in one binade. Only legal within-wave adjacent issue orders may propose
a change. Commit row corrections together if their total bias decreases.
"""

import torch
import triton
import triton.language as tl

from .balanced20 import Clear
from .fidelity20 import Fidelity
from .stripes20 import _propose


@triton.jit
def _support(
    X, IDS, S, H, C, M: tl.constexpr, N: tl.constexpr, D: tl.constexpr, R: tl.constexpr
):
    row = tl.program_id(0)
    cg = tl.program_id(1)
    col = cg * 128 + tl.arange(0, 128)
    p = row * D + col
    first = tl.load(H + row)
    last = M - 1 - tl.load(H + N + row)
    init = tl.load(X + p).to(tl.float32)
    pos = tl.zeros((128,), tl.int32)
    neg = tl.zeros((128,), tl.int32)
    for i in range(first, last + 1):
        if tl.load(IDS + i * R) == row:
            v = tl.load(S + i * D + col).to(tl.float32)
            pos += (v > 0.0).to(tl.int32)
            neg += (v < 0.0).to(tl.int32)
    tl.store(C + p, tl.where((init == 0.0) & ((pos == 0) | (neg == 0)), pos + neg, 0))


@triton.jit
def _balance(
    X, STOCK, A, F, S, T, N: tl.constexpr, D: tl.constexpr, MODE: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.arange(0, 128)
    r = tl.zeros((128,), tl.float64)
    for b in range(D // 128):
        i = row * D + b * 128 + j
        r += tl.load(X + i).to(tl.float64) - tl.load(T + i)
    bias = tl.sum(r, 0)
    total = tl.zeros((128,), tl.float64)
    for b in range(D // 128):
        i = row * D + b * 128 + j
        count = tl.load(F + i)
        initial = tl.load(STOCK + i)
        old = tl.load(X + i)
        truth = tl.load(T + i)
        orig = old.to(tl.float64)
        target = (2.0 * truth - orig).to(tl.float32).to(tl.bfloat16)
        y = target.to(tl.float64)
        a = old.to(tl.uint16, bitcast=True).to(tl.int32)
        c = target.to(tl.uint16, bitcast=True).to(tl.int32)
        midpoint = (
            ((a >> 7) == (c >> 7)) & (tl.abs(a - c) == 1) & (orig + y == 2.0 * truth)
        )
        admissible = (
            (count >= 3)
            & (old == initial)
            & (old == tl.load(A + i))
            & (old == tl.load(A + i + N * D))
        )
        left = (target == tl.load(A + i + 2 * N * D)) | (
            target == tl.load(A + i + 4 * N * D)
        )
        right = (target == tl.load(A + i + 3 * N * D)) | (
            target == tl.load(A + i + 5 * N * D)
        )
        near = left | right
        if MODE == 1:
            near = near & (count > 3)
        elif MODE == 2:
            near = (
                (target == tl.load(A + i + 6 * N * D))
                | (target == tl.load(A + i + 7 * N * D))
                | (target == tl.load(A + i + 8 * N * D))
                | (target == tl.load(A + i + 9 * N * D))
            )
        elif MODE == 3:
            near = left
        elif MODE == 4:
            near = right
        delta = y - orig
        improve = tl.abs(bias + delta) < tl.abs(bias)
        use = (
            admissible
            & near
            & midpoint
            & improve
            & (tl.abs(y) < float("inf"))
            & (tl.abs(truth) < float("inf"))
        )
        tl.store(S + i, tl.where(use, target, old))
        total += tl.where(use, delta, 0.0)
    net = tl.sum(total, 0)
    if (tl.abs(bias + net) < tl.abs(bias)) & (tl.abs(bias) < float("inf")):
        for b in range(D // 128):
            i = row * D + b * 128 + j
            tl.store(X + i, tl.load(S + i))


class Observe:
    def __init__(self, base, cache):
        self.base, self.cache = base, cache

    def __getitem__(self, grid):
        launch = self.base[grid]

        def call(x, *args, **kw):
            out = launch(x, *args, **kw)
            self.cache.copy_(x)
            return out

        return call


class RowTie:
    def __init__(self, base, mode=0, prepare=Fidelity):
        self.base, self.mode, self.prepare = base, mode, prepare

    def __getitem__(self, grid):
        def run(x, idx, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if d < 256 or d % 128 or common != 1 or m < 3 or n * d * 40 > 128 * 1024**2:
                return Clear(self.prepare(self.base, 2), 2)[grid](
                    x, idx, s, bounds, *args, **kw
                )
            a = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            t = torch.empty_like(x, dtype=torch.float64)
            f = torch.empty_like(x, dtype=torch.int32)
            y = torch.empty_like(x)
            current = torch.empty_like(x)
            _propose[(n, d // 128, 10)](x, idx, s, bounds, a, t, *args, **kw)
            _support[(n, d // 128)](x, idx, s, bounds, f, m, n, d, stride, **kw)
            op = Clear(self.prepare(Observe(self.base, current), 2), 2)
            result = op[grid](x, idx, s, bounds, *args, **kw)
            _balance[(n,)](x, current, a, f, y, t, n, d, self.mode, **kw)
            return result

        return run
