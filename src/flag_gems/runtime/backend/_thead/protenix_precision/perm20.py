"""BF16 scatter: exact marginalization of the small within-instruction races.
Each arithmetic path preserves issue order. Uncertain updates have a strict FP64
test and one adjacent BF16 value as the only possible change.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    X,
    I,
    S,
    H,
    V,
    T,
    CODES,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
    INV: tl.constexpr,
):
    row = tl.program_id(0)
    band = tl.program_id(1)
    cols = band * 128 + tl.arange(0, 128)
    p = row * D + cols
    start = tl.load(H + row)
    end = M - 1 - tl.load(H + N + row)
    units: tl.constexpr = D // 128
    size: tl.constexpr = N * D
    single = (start * units + band) // G == (end * units + band) // G
    if (end - start >= 8) & single:
        mass = tl.full((128,), 1, tl.int32)
        positive = tl.zeros((128,), tl.int32)
        negative = tl.zeros((128,), tl.int32)
        three = tl.zeros((128,), tl.int32)
        late = tl.zeros((128,), tl.int32)
        wide = tl.zeros((128,), tl.float64)
        for slot in range(8):
            residue = ((slot + 8 - band % 8) * INV) % 8
            j = start + ((residue + 8 - start % 8) % 8)
            count = tl.zeros((128,), tl.int32)
            a = tl.zeros((128,), tl.float32)
            b = tl.zeros((128,), tl.float32)
            c = tl.zeros((128,), tl.float32)
            while j <= end:
                if tl.load(I + j * R) == row:
                    v = tl.load(S + j * D + cols).to(tl.float32)
                    pos = v > 0.0
                    neg = v < 0.0
                    a = tl.where(count == 0, v, a)
                    b = tl.where(count == 1, v, b)
                    c = tl.where(count == 2, v, c)
                    count += (v != 0.0).to(tl.int32)
                    positive += pos.to(tl.int32)
                    negative += neg.to(tl.int32)
                    wide += v.to(tl.float64)
                j += 8
            k = slot * 3 * size + p
            tl.store(V + k, a)
            tl.store(V + k + size, b)
            tl.store(V + k + size * 2, c)
            radix = tl.where(
                count > 3, 0, tl.where(count == 3, 6, tl.where(count == 2, 2, 1))
            )
            mass *= radix
            three |= (count == 3).to(tl.int32)
            late |= ((slot >= 4) & (count >= 2)).to(tl.int32)
        ok = (
            (positive + negative >= 3)
            & ((positive == 0) | (negative == 0))
            & (tl.load(X + p) == 0.0)
        )
        ok = ok & (mass > 1) & (mass <= 64) & (tl.abs(wide) < float("inf"))
        tl.store(T + p, wide)
        tl.store(CODES + p, tl.where(ok, mass + three * 128 + late * 256, 0))
    else:
        tl.store(CODES + p, tl.full((128,), 0, tl.int32))


@triton.jit
def _evaluate(X, V, T, CODES, CHOICE, FLAGS, LOSS, L: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    code = tl.load(CODES + p)
    if tl.max(code, 0) > 0:
        mass = code & 127
        order = tl.arange(0, 64)[:, None] + tl.zeros((64, B), tl.int32)
        live = order < mass[None, :]
        acc = tl.zeros((64, B), tl.float32)
        for slot in range(8):
            k = slot * 3 * L + p
            a = tl.load(V + k).to(tl.float32)
            b = tl.load(V + k + L).to(tl.float32)
            c = tl.load(V + k + 2 * L).to(tl.float32)
            radix = tl.where(c != 0.0, 6, tl.where(b != 0.0, 2, 1))
            turn = order % radix[None, :]
            order = order // radix[None, :]
            aa = tl.where(
                (turn == 0) | (turn == 2),
                a[None, :],
                tl.where(turn < 4, b[None, :], c[None, :]),
            )
            bb = tl.where(
                (turn == 1) | (turn == 4),
                a[None, :],
                tl.where((turn == 0) | (turn == 5), b[None, :], c[None, :]),
            )
            cc = tl.where(
                (turn == 3) | (turn == 5),
                a[None, :],
                tl.where((turn == 2) | (turn == 4), b[None, :], c[None, :]),
            )
            acc = (acc + aa).to(tl.bfloat16).to(tl.float32)
            acc = (acc + bb).to(tl.bfloat16).to(tl.float32)
            acc = (acc + cc).to(tl.bfloat16).to(tl.float32)
        t = tl.load(T + p)
        x = tl.load(X + p)
        y = x.to(tl.float64)
        gap = tl.abs(acc.to(tl.float64) - t[None, :])
        nearest = tl.min(tl.where(live, gap, float("inf")), 0)
        win = live & (gap == nearest[None, :])
        w = tl.min(tl.where(win, acc, float("inf")), 0)
        wmax = tl.max(tl.where(win, acc, -float("inf")), 0)
        target = w.to(tl.float64)
        best = w.to(tl.bfloat16)
        i = x.to(tl.uint16, bitcast=True).to(tl.int32)
        j = best.to(tl.uint16, bitcast=True).to(tl.int32)
        ok = (wmax == w) & (tl.abs(i - j) == 1) & ((i ^ j) < 32768) & (mass > 0)
        ok = (
            ok
            & (tl.abs(target - t) < tl.abs(y - t))
            & (tl.abs(target) < float("inf"))
            & (tl.abs(y) < float("inf"))
        )
        eq = tl.sum((live & (acc == x[None, :].to(tl.float32))).to(tl.int32), 0)
        alt = tl.sum((live & (acc == w[None, :])).to(tl.int32), 0)
        lo = tl.min(tl.where(live, acc, float("inf")), 0)
        hi = tl.max(tl.where(live, acc, -float("inf")), 0)
        ok = ok & (lo != hi) & (tl.abs(lo) < float("inf")) & (tl.abs(hi) < float("inf"))
        dose = tl.sum(tl.where(live, acc.to(tl.float64) - y[None, :], 0.0), 0)
        gain = (2.0 * dose - (target - y) * mass) * (target - y)
        majority = alt * 2 > mass
        mean = gain > 0.0
        align = gain >= 0.0
        three = (code & 128) != 0
        late = (code & 256) != 0
        blend = ((3.0 * dose + (t - y) * mass) - 2.0 * (target - y) * mass) * (
            target - y
        ) > 0.0
        flags = (
            (majority & mean).to(tl.int32)
            + 2 * majority.to(tl.int32)
            + 4 * mean.to(tl.int32)
        )
        flags += (
            8 * (align & (alt >= eq)).to(tl.int32)
            + 16
            + 32 * (late & (alt >= eq)).to(tl.int32)
        )
        flags += 64 * (three & (alt >= eq)).to(tl.int32) + 128 * align.to(tl.int32)
        flags += (
            512 * blend.to(tl.int32)
            + 1024 * (align & (~three)).to(tl.int32)
            + 2048 * (align & (alt > eq)).to(tl.int32)
        )
        tl.store(CHOICE + p, best)
        tl.store(FLAGS + p, tl.where(ok, flags, 0))
        tl.store(LOSS + p, tl.where(ok, gain / tl.maximum(mass, 1).to(tl.float64), 0.0))
    else:
        tl.store(FLAGS + p, tl.full((B,), 0, tl.int32))
        tl.store(LOSS + p, tl.zeros((B,), tl.float64))


@triton.jit
def _commit(X, CHOICE, FLAGS, LOSS, METHOD):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    flags = tl.load(FLAGS + p)
    if tl.max(flags, 0) > 0:
        use = (flags & (1 << METHOD)) != 0
        if METHOD == 8:
            use = (flags != 0) & (tl.sum(tl.load(LOSS + p), 0) >= 0.0)
        tl.store(X + p, tl.load(CHOICE + p, mask=use, other=0.0), mask=use)


class Ties:
    def __init__(self, base, method, record=None):
        self.base, self.method, self.record = base, method, record

    def __getitem__(self, grid):
        def apply(x, i, s, bounds, m, n, d, stride, groups, step, common, inv, **kw):
            args = m, n, d, stride, groups, step, common, inv
            if d < 256 or d % 128 or common != 1 or m < 2 or n * d * 80 > 128 * 1024**2:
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

            def select(z, j):
                _commit[(n * d // 128,)](z, picked, flags, loss, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(12)])
            if self.method >= 0:
                select(x, self.method)

        return apply
