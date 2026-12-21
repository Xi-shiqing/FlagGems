"""Numerical admissibility for BF16 scatter corrections.

Use a conservative correction if the reduction in residual norm provided
by the additional corrections is smaller than a BF16 unit roundoff.
All decisions are local to this operator, including the FP64 check.
"""

import torch
import triton
import triton.language as tl

from .delay20 import _decide, _move, _write
from .perm20 import _evaluate, _pack


@triton.jit
def _truth(
    X,
    indices,
    S,
    H,
    A,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    p = row * D + col
    start = tl.load(H + row)
    end = M - 1 - tl.load(H + N + row)
    a = tl.load(X + p).to(tl.float64)
    for j in range(start, end + 1):
        if tl.load(indices + j * R) == row:
            a += tl.load(S + j * D + col).to(tl.float64)
    tl.store(A + p, a)


@triton.jit
def _errors(X, A, P, F, E):
    t = tl.program_id(0)
    p = t * 128 + tl.arange(0, 128)
    truth = tl.load(A + p)
    old = tl.load(X + p).to(tl.float64)
    flag = tl.load(F + p)
    new = tl.load(P + p, mask=flag != 0, other=0.0).to(tl.float64)
    x = old - truth
    y = tl.where((flag & 2048) != 0, new, old) - truth
    z = tl.where((flag & 256) != 0, new, old) - truth
    tl.store(E + t * 3, tl.sum(x * x, 0))
    tl.store(E + t * 3 + 1, tl.sum(y * y, 0))
    tl.store(E + t * 3 + 2, tl.sum(z * z, 0))


@triton.jit
def _compare(E, C, U: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0)
    i = tl.arange(0, B)
    x = tl.zeros((B,), tl.float64)
    y = tl.zeros((B,), tl.float64)
    z = tl.zeros((B,), tl.float64)
    for k in range(tl.cdiv(U, B)):
        p = k * B + i
        offset = (t * U + p) * 3
        x += tl.load(E + offset, mask=p < U, other=0.0)
        y += tl.load(E + offset + 1, mask=p < U, other=0.0)
        z += tl.load(E + offset + 2, mask=p < U, other=0.0)
    original = tl.sum(x, 0)
    safe = tl.sum(y, 0)
    refined = tl.sum(z, 0)
    move = refined * 65536.0 < safe * 65025.0
    best = tl.where(move, refined, safe)
    usable = (original < float("inf")) & (best <= original)
    bits = tl.where(move, 256, 2048)
    tl.store(
        C + t,
        tl.where(usable, bits, 0)
        + tl.where(usable & (best * 65536.0 < original * 65025.0), bits * 4096, 0),
    )


@triton.jit
def _accept(F, S, R, T, K: tl.constexpr):
    t = tl.program_id(0)
    p = t * 128 + tl.arange(0, 128)
    f = tl.load(F + p)
    g = tl.load(S)
    r = tl.load(R + t // K)
    a = tl.load(T + t)
    out = (
        ((f & g) != 0).to(tl.int32)
        + 2 * ((f & r) != 0).to(tl.int32)
        + 4 * ((f & a) != 0).to(tl.int32)
    )
    out += (
        8 * ((f & (g >> 12)) != 0).to(tl.int32)
        + 16 * ((f & (r >> 12)) != 0).to(tl.int32)
        + 32 * ((f & (a >> 12)) != 0).to(tl.int32)
    )
    tl.store(F + p, out)


class Judged:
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
            e = torch.empty((tiles, 3), dtype=torch.float64, device=x.device)
            select_all = torch.empty((1,), dtype=torch.int32, device=x.device)
            rows = torch.empty((n,), dtype=torch.int32, device=x.device)
            bands = torch.empty((tiles,), dtype=torch.int32, device=x.device)
            _errors[(tiles,)](x, truth, picked, flags, e, **kw)
            _compare[(1,)](e, select_all, tiles, 128, **kw)
            _compare[(n,)](e, rows, d // 128, 16, **kw)
            _compare[(tiles,)](e, bands, 1, 16, **kw)
            _accept[(tiles,)](flags, select_all, rows, bands, d // 128, **kw)

            def select(z, j):
                _write[(n * d // 128,)](z, picked, flags, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(6)])
            if self.method >= 0:
                select(x, self.method)

        return apply
