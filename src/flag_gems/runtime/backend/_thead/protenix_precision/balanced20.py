"""Correct a BF16 scatter on two adjacent issue slots with no same-slot disagreement.

A short dependent chain has only two inexact adds. A long one has three or more.
Compute both physical local orders. The long-chain correction is symmetric.
Optionally require opposing short-chain corrections, to avoid a new rounding bias.
"""

import torch
import triton
import triton.language as tl

from .stripes20 import _propose


@triton.jit
def _terms(
    X,
    I,
    S,
    H,
    PART,
    T,
    COUNT,
    VETO,
    BAL,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * 128 + tl.arange(0, 128)
    p = row * D + col
    first = tl.load(H + row)
    hi = M - 1 - tl.load(H + N + row)
    init = tl.load(X + p).to(tl.float32)
    cnt = tl.zeros((128,), tl.int32)
    sign = tl.zeros((128,), tl.int32)
    for j in range(first, hi + 1):
        if tl.load(I + j * R) == row:
            v = tl.load(S + j * D + col).to(tl.float32)
            cnt += (v != 0.0).to(tl.int32)
            sign += (v < 0.0).to(tl.int32)
    # Avoid crossing any active sign boundary. Store an inactive count for mixed signs.
    count = tl.where((sign == 0) | (sign == cnt), cnt, 0)
    tl.store(COUNT + p, count)
    f = tl.load(PART + p).to(tl.float64)
    r = tl.load(PART + N * D + p).to(tl.float64)
    err = tl.load(T + p)
    bad = (f != r) | (init != 0.0) | (~(tl.abs(err) < float("inf")))
    if tl.max(bad.to(tl.int32), 0) != 0:
        tl.atomic_or(VETO, 1, sem="relaxed")
    a = tl.load(PART + 6 * N * D + p).to(tl.float64)
    b = tl.load(PART + 8 * N * D + p).to(tl.float64)
    newer = tl.where(tl.abs(b - err) < tl.abs(a - err), b, a)
    short = (count == 3) & (tl.abs(newer - err) < tl.abs(f - err))
    votes = short.to(tl.int32)
    if tl.sum(votes, 0) > 0:
        tl.atomic_add(BAL, tl.sum(votes * (newer > f).to(tl.int32), 0), sem="relaxed")
        tl.atomic_add(
            BAL + 1, tl.sum(votes * (newer < f).to(tl.int32), 0), sem="relaxed"
        )


@triton.jit
def _correct(X, PART, T, COUNT, VETO, BAL, LEN: tl.constexpr, METHOD: tl.constexpr):
    if tl.load(VETO) == 0:
        p = tl.program_id(0) * 128 + tl.arange(0, 128)
        count = tl.load(COUNT + p)
        x = tl.load(X + p)
        base = x.to(tl.float64)
        first = tl.load(PART + p).to(tl.float64)
        t = tl.load(T + p)
        left = tl.load(PART + 6 * LEN + p).to(tl.float64)
        right = tl.load(PART + 8 * LEN + p).to(tl.float64)
        rev = tl.load(PART + 7 * LEN + p).to(tl.float64)
        other = tl.load(PART + 9 * LEN + p).to(tl.float64)
        asc = tl.where(tl.abs(left - t) <= tl.abs(right - t), left, right)
        desc = tl.where(tl.abs(rev - t) <= tl.abs(other - t), rev, other)
        either = tl.where(tl.abs(asc - t) <= tl.abs(desc - t), asc, desc)
        choice = tl.where(count >= 4, either, asc)
        short = tl.load(BAL) > 0
        short = short & (tl.load(BAL + 1) > 0)
        accepted = (count >= 4) | ((count == 3) & short)
        if METHOD == 0:
            accepted = count >= 4
        elif METHOD == 1:
            accepted = count >= 3
        elif METHOD == 2:
            accepted = count >= 3
            choice = asc
        elif METHOD == 3:
            accepted = count >= 3
            choice = desc
        elif METHOD == 4:
            accepted = count >= 3
            choice = tl.where(count >= 4, asc, desc)
        elif METHOD == 5:
            accepted = count == 3
            choice = either
        val = choice.to(tl.float32).to(tl.bfloat16)
        ia = x.to(tl.uint16, bitcast=True).to(tl.int32)
        ib = val.to(tl.uint16, bitcast=True).to(tl.int32)
        near = (tl.abs(ia - ib) == 1) & ((ia ^ ib) < 32768)
        write = (
            (base == first)
            & accepted
            & near
            & (tl.abs(choice - t) < tl.abs(base - t))
            & (tl.abs(choice) < float("inf"))
            & (tl.abs(base) < float("inf"))
        )
        tl.store(X + p, val, write)


class Clear:
    def __init__(self, base, method, record=None):
        self.base, self.method, self.record = base, method, record

    def __getitem__(self, grid):
        def apply(x, i, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if d < 256 or common != 1 or m < 3 or n * d * 32 > 128 * 1024**2:
                return self.base[grid](x, i, s, bounds, *args, **kw)
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            count = torch.empty_like(x, dtype=torch.int32)
            veto = torch.zeros((1,), device=x.device, dtype=torch.int32)
            balance = torch.zeros((2,), device=x.device, dtype=torch.int32)
            _propose[(n, d // 128, 10)](x, i, s, bounds, part, exact, *args, **kw)
            _terms[(n, d // 128)](
                x,
                i,
                s,
                bounds,
                part,
                exact,
                count,
                veto,
                balance,
                m,
                n,
                d,
                stride,
                **kw,
            )
            self.base[grid](x, i, s, bounds, *args, **kw)

            def select(z, j):
                _correct[(n * d // 128,)](
                    z, part, exact, count, veto, balance, n * d, j, **kw
                )
                return z

            if self.record is not None:
                self.record(part, exact, x, [select(x.clone(), j) for j in range(7)])
            if self.method >= 0:
                select(x, self.method)

        return apply
