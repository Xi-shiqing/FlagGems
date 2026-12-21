"""Keep forward and reversed sums at the same BF16 rounding distance.
Change only unambiguous triples for which an adjacent-slot reordering also
produces the reversed result and strictly reduces the channel residual.
"""

import torch
import triton
import triton.language as tl

from .stripes20 import _propose


@triton.jit
def _reverse(
    X,
    IDS,
    S,
    BOUNDS,
    REV,
    GOOD,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    cg = tl.program_id(1)
    col = cg * 128 + tl.arange(0, 128)
    p = row * D + col
    first = tl.load(BOUNDS + row)
    last = M - 1 - tl.load(BOUNDS + N + row)
    init = tl.load(X + p).to(tl.float32)
    acc = init
    cnt = tl.zeros((128,), tl.int32)
    neg = tl.zeros((128,), tl.int32)
    if first <= last:
        units: tl.constexpr = D // 128
        begin = (first * units + cg) // GROUPS
        end = (last * units + cg) // GROUPS
        for phase in range(begin, end + 1):
            lo = tl.maximum(first, (phase * GROUPS - cg + units - 1) // units)
            hi = tl.minimum(last, ((phase + 1) * GROUPS - 1 - cg) // units)
            for it in range(8):
                for src in range(lo, hi + 1):
                    if (src * units + cg) % 8 == 7 - it:
                        if tl.load(IDS + src * STRIDE) == row:
                            v = tl.load(S + src * D + col).to(tl.float32)
                            cnt += (v != 0.0).to(tl.int32)
                            neg += (v < 0.0).to(tl.int32)
                            acc = (acc + v).to(tl.bfloat16).to(tl.float32)
    tl.store(REV + p, acc)
    tl.store(
        GOOD + p,
        ((init == 0.0) & (cnt == 3) & ((neg == 0) | (neg == cnt))).to(tl.int32),
    )


@triton.jit
def _test(
    X,
    BASE,
    REV,
    GOOD,
    T,
    PART,
    N: tl.constexpr,
    D: tl.constexpr,
    B: tl.constexpr,
    W: tl.constexpr,
    MODE: tl.constexpr,
):
    col = tl.program_id(0) * W + tl.arange(0, W)
    resid = tl.zeros((B, W), tl.float64)
    for g in range(tl.cdiv(N, B)):
        r = g * B + tl.arange(0, B)
        p = r[:, None] * D + col[None, :]
        mask = r[:, None] < N
        resid += tl.load(X + p, mask, 0.0).to(tl.float64) - tl.load(T + p, mask, 0.0)
    e = tl.sum(resid, 0)
    diff = tl.zeros((B, W), tl.float64)
    for g in range(tl.cdiv(N, B)):
        r = g * B + tl.arange(0, B)
        p = r[:, None] * D + col[None, :]
        mask = r[:, None] < N
        y = tl.load(X + p, mask, 0.0)
        old = tl.load(BASE + p, mask, 0.0)
        new = tl.load(REV + p, mask, 0.0)
        same = tl.load(GOOD + p, mask, 0) == 1
        same = (
            same
            & (old == y)
            & (old == tl.load(PART + p, mask, 0.0))
            & (old == tl.load(PART + N * D + p, mask, 0.0))
        )
        ca = old.to(tl.uint16, bitcast=True).to(tl.int32)
        cb = new.to(tl.uint16, bitcast=True).to(tl.int32)
        near = (tl.abs(ca - cb) == 1) & ((ca ^ cb) < 32768)
        t = tl.load(T + p, mask, 0.0)
        tie = (tl.abs(e[None, :]) < float("inf")) & (
            tl.abs(t - new.to(tl.float64)) == tl.abs(t - old.to(tl.float64))
        )
        asc = (new == tl.load(PART + 2 * N * D + p, mask, 0.0)) | (
            new == tl.load(PART + 4 * N * D + p, mask, 0.0)
        )
        desc = (new == tl.load(PART + 3 * N * D + p, mask, 0.0)) | (
            new == tl.load(PART + 5 * N * D + p, mask, 0.0)
        )
        late = (
            (new == tl.load(PART + 6 * N * D + p, mask, 0.0))
            | (new == tl.load(PART + 7 * N * D + p, mask, 0.0))
            | (new == tl.load(PART + 8 * N * D + p, mask, 0.0))
            | (new == tl.load(PART + 9 * N * D + p, mask, 0.0))
        )
        choose = asc | desc
        if MODE == 1:
            choose = asc
        elif MODE == 2:
            choose = desc
        elif MODE == 3:
            choose = late
        elif MODE == 4:
            choose = choose & (~late)
        elif MODE == 5:
            choose = desc & late
        elif MODE == 6:
            choose = asc & late
        dv = new.to(tl.float64) - old.to(tl.float64)
        use = (
            mask
            & same
            & near
            & tie
            & choose
            & (tl.abs(e[None, :] + dv) < tl.abs(e[None, :]))
        )
        tl.store(GOOD + p, use.to(tl.int32), mask)
        diff += tl.where(use, dv, 0.0)
    ok = tl.abs(e + tl.sum(diff, 0)) < tl.abs(e)
    for g in range(tl.cdiv(N, B)):
        r = g * B + tl.arange(0, B)
        p = r[:, None] * D + col[None, :]
        mask = r[:, None] < N
        write = mask & ok[None, :] & (tl.load(GOOD + p, mask, 0) == 1)
        tl.store(X + p, tl.load(REV + p, write, 0.0), write)


class Midchannel:
    def __init__(self, main, mode=0):
        self.main, self.mode = main, mode

    def __getitem__(self, grid):
        def apply(x, i, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if d < 256 or common != 1 or m < 3 or n * d * 36 > 128 * 1024**2:
                return self.main[grid](x, i, s, bounds, *args, **kw)
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            rev = torch.empty_like(x)
            truth = torch.empty_like(x, dtype=torch.float64)
            good = torch.empty_like(x, dtype=torch.int32)
            _propose[(n, d // 128, 10)](x, i, s, bounds, part, truth, *args, **kw)
            _reverse[(n, d // 128)](
                x, i, s, bounds, rev, good, m, n, d, stride, groups, **kw
            )
            self.main[grid](x, i, s, bounds, *args, **kw)
            _test[(d // 8,)](
                x, part[0], rev, good, truth, part, n, d, 16, 8, self.mode, **kw
            )

        return apply
