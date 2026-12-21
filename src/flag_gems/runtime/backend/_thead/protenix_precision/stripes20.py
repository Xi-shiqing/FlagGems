"""Two-issue collision model for feature-contiguous scatter.
Every candidate reorders only distinct blocks in adjacent instruction slots.
FP64 evaluates the rounding residue but not the storage dtype.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _propose(
    X,
    IDS,
    S,
    BOUNDS,
    PART,
    TARGET,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
    GROUPS: tl.constexpr,
    STEP: tl.constexpr,
    COMMON: tl.constexpr,
    INV: tl.constexpr,
):
    row = tl.program_id(0)
    cg = tl.program_id(1)
    mode = tl.program_id(2)
    col = cg * 128 + tl.arange(0, 128)
    first = tl.load(BOUNDS + row)
    last = M - 1 - tl.load(BOUNDS + N + row)
    acc = tl.load(X + row * D + col).to(tl.float32)
    wide = acc.to(tl.float64)
    if first <= last:
        units: tl.constexpr = D // 128
        begin = (first * units + cg) // GROUPS
        end = (last * units + cg) // GROUPS
        for phase in range(begin, end + 1):
            lo = tl.maximum(first, (phase * GROUPS - cg + units - 1) // units)
            hi = tl.minimum(last, ((phase + 1) * GROUPS - 1 - cg) // units)
            # Modes 0-1 are strict. 2-3 and 4-5 coalesce even and odd pairs.
            # 6-7 and 8-9 coalesce the same pairs only in the second half.
            # For adjacent slots different source rows imply distinct CTAs.
            align = (mode // 2 - 1) % 2
            asc = mode % 2 == 0
            step = 0
            while step < 8:
                two = (
                    (mode >= 2)
                    & (step % 2 == align)
                    & (step < 7)
                    & ((mode < 6) | (step >= 4))
                )
                top = step + two.to(tl.int32)
                src = tl.where(asc, lo, hi)
                while (src >= lo) & (src <= hi):
                    slot = (src * units + cg) % 8
                    if (slot >= step) & (slot <= top):
                        if tl.load(IDS + src * STRIDE) == row:
                            v = tl.load(S + src * D + col)
                            acc = (
                                (acc + v.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                            )
                            wide += v.to(tl.float64)
                    src += tl.where(asc, 1, -1)
                step = top + 1
    tl.store(PART + (mode * N + row) * D + col, acc)
    if mode == 0:
        tl.store(TARGET + row * D + col, wide)


@triton.jit
def _guard(X, PART, TARGET, SIZE: tl.constexpr, B: tl.constexpr, METHOD: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + p)
    y = x.to(tl.float64)
    exact = tl.load(TARGET + p)
    f = tl.load(PART + p).to(tl.float64)
    r = tl.load(PART + SIZE + p).to(tl.float64)
    a = tl.load(PART + 2 * SIZE + p).to(tl.float64)
    c = tl.load(PART + 4 * SIZE + p).to(tl.float64)
    e = tl.load(PART + 6 * SIZE + p).to(tl.float64)
    g = tl.load(PART + 7 * SIZE + p).to(tl.float64)
    h = tl.load(PART + 8 * SIZE + p).to(tl.float64)
    i = tl.load(PART + 9 * SIZE + p).to(tl.float64)
    stable = (f == r) & (y == f)
    old = tl.abs(y - exact)
    if METHOD == 0:
        # For a collision of the two last issue pairs the older block arrives first.
        candidate = e
        use = stable
    elif METHOD == 1:
        candidate = tl.where(tl.abs(h - exact) < tl.abs(e - exact), h, e)
        use = stable
    elif METHOD == 2:
        candidate = tl.where(tl.abs(g - exact) < tl.abs(e - exact), g, e)
        use = stable
    elif METHOD == 3:
        candidate = tl.where(tl.abs(a - exact) < tl.abs(c - exact), a, c)
        use = stable
    elif METHOD == 4:
        # Rank only physical results with a strict reduction of the error.
        candidate = tl.where(tl.abs(e - exact) < tl.abs(g - exact), e, g)
        alt = tl.where(tl.abs(h - exact) < tl.abs(i - exact), h, i)
        candidate = tl.where(
            tl.abs(candidate - exact) < tl.abs(alt - exact), candidate, alt
        )
        use = stable
    elif METHOD == 5:
        # Commit an entire adjacent pair only if L1 and L2 improve together.
        candidate = e
        use = stable
    elif METHOD == 6:
        candidate = tl.where(tl.abs(r - exact) < tl.abs(f - exact), r, f)
        use = f != r
    else:
        # Combine the same two issue windows by their mean, then
        # round to an observed result. Preserve strict order on ties.
        mu = (e + g + h + i + f + r + f + r) * 0.125
        target = (mu + exact) * 0.5
        candidate = tl.where(tl.abs(e - target) < tl.abs(g - target), e, g)
        alt = tl.where(tl.abs(h - target) < tl.abs(i - target), h, i)
        candidate = tl.where(
            tl.abs(candidate - target) < tl.abs(alt - target), candidate, alt
        )
        use = tl.abs(candidate - target) < tl.abs(y - target)
    yi = x.to(tl.uint16, bitcast=True).to(tl.int32)
    val = candidate.to(tl.float32).to(tl.bfloat16)
    ci = val.to(tl.uint16, bitcast=True).to(tl.int32)
    near = (tl.abs(yi - ci) == 1) & ((yi ^ ci) < 32768)
    if METHOD != 5:
        use = use & (tl.abs(candidate - exact) < old)
    ok = (
        (tl.abs(y) < float("inf"))
        & (tl.abs(exact) < float("inf"))
        & (tl.abs(candidate) < float("inf"))
    )
    if METHOD == 5:
        da = tl.where(near & use & ok, tl.abs(e - exact) - old, 0.0)
        ds = tl.where(near & use & ok, (e - y) * ((e - exact) + (y - exact)), 0.0)
        use = use & (tl.sum(da, 0) <= 0.0) & (tl.sum(ds, 0) < 0.0)
    tl.store(X + p, val, near & use & ok)


class Local:
    def __init__(self, orig, method, record=None):
        self.orig = orig
        self.method = method
        self.record = record

    def __getitem__(self, grid):
        def apply(x, idx, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if d < 256 or common != 1 or m < 2 or n * d * 28 > 128 * 1024**2:
                return self.orig[grid](x, idx, s, bounds, *args, **kw)
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            _propose[(n, d // 128, 10)](x, idx, s, bounds, part, exact, *args, **kw)
            self.orig[grid](x, idx, s, bounds, *args, **kw)

            def select(z, i):
                _guard[(n * d // 128,)](
                    z,
                    part,
                    exact,
                    n * d,
                    128,
                    i,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                return z

            if self.record is not None:
                self.record(part, exact, x, [select(x.clone(), i) for i in range(8)])
            if self.method >= 0:
                select(x, self.method)

        return apply
