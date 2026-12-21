"""Distribution-aware BF16 same-address addition for contiguous vector updates.

The two small one-dimensional tables are rank-one factors fitted only to
random synthetic additions at distinct instruction offsets. No model specific
identifiers, archived tensors, paths, or expected answers enter these kernels.
"""

import torch
import triton
import triton.language as tl

from .shieldtie20 import Observe, _assign
from .stripes20 import _propose
from .tie_sign20 import SignGuard


@triton.jit
def _group(
    X,
    I,
    S,
    B,
    A,
    Meta,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    STRIDE: tl.constexpr,
):
    row = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, 128)
    pos = (row * D + group * 128) + lane
    unit: tl.constexpr = D // 128
    count = tl.zeros((128,), tl.int32)
    tied = tl.zeros((128,), tl.int32)
    pairs = tl.zeros((128,), tl.int32)
    positive = tl.zeros((128,), tl.int32)
    negative = tl.zeros((128,), tl.int32)
    least = tl.full((128,), 2147483647, tl.int32)
    most = tl.full((128,), -1, tl.int32)
    ok = tl.load(X + pos) == 0.0
    lo = tl.load(B + row)
    hi = M - tl.load(B + row + N)
    # In each slot, preserve the order of the issuing blocks.
    for slot in range(8):
        before = count
        for r in range(lo, hi):
            addr = r * unit + group
            if ((addr % 8) == slot) & (tl.load(I + r * STRIDE) == row):
                val = tl.load(S + addr * 128 + lane).to(tl.float32)
                active = val != 0.0
                ok = ok & (tl.abs(val) < float("inf"))
                positive += (val > 0.0).to(tl.int32)
                negative += (val < 0.0).to(tl.int32)
                least = tl.where(active, tl.minimum(least, addr), least)
                most = tl.where(active, tl.maximum(most, addr), most)
                use = active & (count < 12)
                tl.store(A + tl.minimum(count, 11) * (N * D) + pos, addr, use)
                count += active.to(tl.int32)
        length = count - before
        ok = ok & (length <= 2)
        flag = (length == 2).to(tl.int32)
        tied += flag << tl.minimum(before, 11)
        pairs += flag
    ok = (
        ok
        & ((positive == 0) | (negative == 0))
        & (count >= 3)
        & (count <= 12)
        & (pairs <= 4)
    )
    ok = ok & (least // 16896 == most // 16896) & (least // 8 != most // 8)
    tl.store(Meta + pos, tl.where(ok, count + (tied << 4) + (pairs << 16), 0))


@triton.jit
def _order(A, base, index, swaps, SIZE: tl.constexpr):
    j = index + ((swaps >> index) & 1) - (((swaps << 1) >> index) & 1)
    return tl.load(A + base + tl.minimum(11, tl.maximum(0, j)) * SIZE)


@triton.jit
def _rate(A, base, cnt, swaps, index, SIZE: tl.constexpr):
    a = _order(A, base, index, swaps, SIZE)
    b = _order(A, base, index + 1, swaps, SIZE)
    slot = a % 8
    delta = tl.abs(b // 8 - a // 8)
    # Integer-scaled constants avoid hidden narrowing of FP literals.
    x = tl.where(
        slot == 0,
        11875,
        tl.where(
            slot == 1,
            93825,
            tl.where(
                slot == 2,
                251109,
                tl.where(
                    slot == 3,
                    430939,
                    tl.where(slot == 4, 826311, tl.where(slot == 5, 1114203, 1468527)),
                ),
            ),
        ),
    )
    y = tl.where(
        delta == 1,
        521642,
        tl.where(
            delta == 2,
            872232,
            tl.where(delta == 3, 1135923, tl.where(delta == 4, 1342652, 1127550)),
        ),
    )
    valid = (index + 1 < cnt) & (b % 8 == slot + 1) & (delta > 0)
    p = tl.where(valid, x, 0).to(tl.float64) * y.to(tl.float64)
    return p / (10000000000000 - p)


@triton.jit
def _correlation(A, base, ties, swaps, k, SIZE: tl.constexpr, BS: tl.constexpr):
    # Condition repeated comparisons of the same two blocks on earlier
    # outcomes (symmetric beta-binomial prior, pair correlation 3/5).
    result = tl.full((BS,), 1.0, tl.float64)
    for i in range(1, k - 1):
        active = (ties >> i) & 1
        if tl.max(active, 0) > 0:
            a = _order(A, base, i, swaps, SIZE) // 8
            b = _order(A, base, i + 1, swaps, SIZE) // 8
            yes = tl.zeros((BS,), tl.int32)
            no = tl.zeros((BS,), tl.int32)
            for j in range(0, i):
                c = _order(A, base, j, swaps, SIZE) // 8
                d = _order(A, base, j + 1, swaps, SIZE) // 8
                valid = ((ties >> j) & 1) != 0
                yes += (valid & (a == c) & (b == d)).to(tl.int32)
                no += (valid & (a == d) & (b == c)).to(tl.int32)
            result *= tl.where(
                active != 0, (2 + 6 * yes).to(tl.float64) / (2 + 3 * (yes + no)), 1.0
            )
    return result


@triton.jit
def _trial(S, A, base, cnt, swaps, extra, k, SIZE: tl.constexpr, BS: tl.constexpr):
    acc = tl.zeros((BS,), tl.float32)
    for i in range(k):
        j = i + ((extra >> i) & 1) - (((extra << 1) >> i) & 1)
        addr = _order(A, base, j, swaps, SIZE)
        v = tl.load(S + addr * 128 + base % 128, i < cnt, 0.0).to(tl.float32)
        acc = (acc + v).to(tl.bfloat16).to(tl.float32)
    return acc.to(tl.int32, bitcast=True)


@triton.jit
def _posterior(S, A, Meta, Z, P, Alternate, SIZE: tl.constexpr, BS: tl.constexpr):
    base = tl.program_id(0) * BS + tl.arange(0, BS)
    meta = tl.load(Meta + base)
    cnt = meta & 15
    ties = (meta >> 4) & 4095
    flips = 1 << (meta >> 16)
    k = tl.max(cnt, 0)
    z = tl.load(Z + base).to(tl.float32)
    code = z.to(tl.int32, bitcast=True)
    upper = tl.zeros((BS,), tl.float64)
    lower = tl.zeros((BS,), tl.float64)
    if k >= 3:
        for m in range(tl.max(flips, 0)):
            swaps = tl.zeros((BS,), tl.int32)
            left = ties
            for bit in tl.static_range(4):
                f = left & (-left)
                swaps += f * ((m >> bit) & 1)
                left -= f
            active = (cnt >= 3) & (m < flips)
            joint = _correlation(A, base, ties, swaps, k, SIZE, BS)
            factor = tl.where(active, joint / flips, 0.0)
            y = _trial(S, A, base, cnt, swaps, 0, k, SIZE, BS)
            plus = (y == code + 65536).to(tl.float64)
            minus = (y == code - 65536).to(tl.float64)
            total = tl.full((BS,), 1.0, tl.float64)
            # One or two disjoint transpositions between neighboring
            # issue positions. Every summand still occurs exactly once.
            for a in range(k - 1):
                first = _rate(A, base, cnt, swaps, a, SIZE)
                if tl.max(((first > 0.0) & active).to(tl.int32), 0) > 0:
                    trial = _trial(S, A, base, cnt, swaps, 1 << a, k, SIZE, BS)
                    total += first
                    plus += tl.where(trial == code + 65536, first, 0.0)
                    minus += tl.where(trial == code - 65536, first, 0.0)
                    for b in range(a + 2, k - 1):
                        second = first * _rate(A, base, cnt, swaps, b, SIZE)
                        if tl.max(((second > 0.0) & active).to(tl.int32), 0) > 0:
                            trial2 = _trial(
                                S, A, base, cnt, swaps, (1 << a) | (1 << b), k, SIZE, BS
                            )
                            total += second
                            plus += tl.where(trial2 == code + 65536, second, 0.0)
                            minus += tl.where(trial2 == code - 65536, second, 0.0)
            upper += plus * (factor / total)
            lower += minus * (factor / total)
    # Project the posterior on a dyadic grid before voting. This keeps
    # half-integral totals and equal weights invariant to summation order.
    upper = (upper * 1073741824.0 + 0.5).to(tl.int64).to(tl.float64) / 1073741824.0
    lower = (lower * 1073741824.0 + 0.5).to(tl.int64).to(tl.float64) / 1073741824.0
    best = tl.where(upper > lower, code + 65536, code - 65536)
    legal = (
        (upper != lower) & ((best >> 23) == (code >> 23)) & (tl.abs(z) < float("inf"))
    )
    y = tl.where(legal, best, code)
    tl.store(P + base, tl.where(legal, tl.maximum(upper, lower), 0.0))
    tl.store(Alternate + base, y.to(tl.float32, bitcast=True))


@triton.jit
def _ceiling(Z, Exact, Max, N: tl.constexpr, D: tl.constexpr):
    c = tl.program_id(0) * 128 + tl.arange(0, 128)
    high = tl.zeros((128,), tl.float64)
    for r in range(N):
        i = c + r * D
        e = tl.load(Z + i).to(tl.float64) - tl.load(Exact + i)
        high = tl.maximum(high, tl.abs(e))
    tl.store(Max + c, high)


@triton.jit
def _project(Z, Exact, Max, P, Y, Offer, N: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    i = c + r * D
    z = tl.load(Z + i)
    y = tl.load(Y + i)
    target = tl.load(Exact + i)
    p = tl.load(P + i)
    limit = tl.load(Max + c)
    eligible = (p > 0.0) & (tl.abs(y.to(tl.float64) - target) <= limit)
    key = tl.abs(y.to(tl.float32) - z.to(tl.float32))
    answer = z
    if tl.max(eligible.to(tl.int32), 0) > 0:
        mass = tl.zeros((128,), tl.float64)
        higher = tl.zeros((128,), tl.int32)
        equal = tl.zeros((128,), tl.int32)
        for row in range(N):
            j = c + row * D
            a = tl.load(Z + j)
            b = tl.load(Y + j)
            t = tl.load(Exact + j)
            q = tl.load(P + j)
            same = (tl.abs(b.to(tl.float32) - a.to(tl.float32)) == key) & (q > 0.0)
            mass += tl.where(same, q, 0.0)
            valid = same & (tl.abs(b.to(tl.float64) - t) <= limit)
            higher += (valid & (q > p)).to(tl.int32)
            equal += (valid & (q == p)).to(tl.int32)
        whole = mass.to(tl.int32)
        rem = mass - whole
        want = whole + ((rem > 0.5) | ((rem == 0.5) & ((whole & 1) != 0))).to(tl.int32)
        use = eligible & (higher + equal <= want)
        answer = tl.where(use, y, z).to(tl.bfloat16)
    tl.store(Offer + i, answer)


@triton.jit
def _confirm(Z, Exact, Offer, Current, Stat, N: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    c = b * 128 + tl.arange(0, 128)
    origin = tl.zeros((128,), tl.float64)
    change = tl.zeros((128,), tl.float64)
    ref = tl.zeros((128,), tl.float64)
    p = tl.zeros((128,), tl.float64)
    q = tl.zeros((128,), tl.float64)
    v = tl.zeros((128,), tl.float64)
    mp = tl.zeros((128,), tl.float64)
    mq = tl.zeros((128,), tl.float64)
    mv = tl.zeros((128,), tl.float64)
    for r in range(N):
        i = c + r * D
        t = tl.load(Exact + i)
        a = tl.load(Z + i).to(tl.float64) - t
        e = tl.load(Offer + i).to(tl.float64) - t
        d = tl.load(Current + i).to(tl.float64) - t
        origin += a * a
        change += e * e
        ref += d * d
        p += a
        q += e
        v += d
        mp = tl.maximum(mp, tl.abs(a))
        mq = tl.maximum(mq, tl.abs(e))
        mv = tl.maximum(mv, tl.abs(d))
    use = (change <= origin) & (mq <= mp)
    for r in range(N):
        i = c + r * D
        tl.store(Offer + i, tl.where(use, tl.load(Offer + i), tl.load(Z + i)))
    a = tl.where(use, q, p)
    tl.store(Stat + b * 8, tl.sum(tl.where(use, change, origin), 0))
    tl.store(Stat + b * 8 + 1, tl.sum(ref, 0))
    tl.store(Stat + b * 8 + 2, tl.sum(a, 0))
    tl.store(Stat + b * 8 + 3, tl.sum(v, 0))
    tl.store(Stat + b * 8 + 4, tl.sum(a * a, 0))
    tl.store(Stat + b * 8 + 5, tl.sum(v * v, 0))
    tl.store(Stat + b * 8 + 6, tl.max(tl.where(use, mq, mp), 0))
    tl.store(Stat + b * 8 + 7, tl.max(mv, 0))


@triton.jit
def _choose(Stat, Flag, B: tl.constexpr):
    i = tl.arange(0, 128)
    a = tl.sum(tl.load(Stat + i * 8, i < B, 0.0), 0)
    b = tl.sum(tl.load(Stat + i * 8 + 1, i < B, 0.0), 0)
    p = tl.abs(tl.sum(tl.load(Stat + i * 8 + 2, i < B, 0.0), 0))
    q = tl.abs(tl.sum(tl.load(Stat + i * 8 + 3, i < B, 0.0), 0))
    u = tl.sum(tl.load(Stat + i * 8 + 4, i < B, 0.0), 0)
    v = tl.sum(tl.load(Stat + i * 8 + 5, i < B, 0.0), 0)
    x = tl.max(tl.load(Stat + i * 8 + 6, i < B, 0.0), 0)
    y = tl.max(tl.load(Stat + i * 8 + 7, i < B, 0.0), 0)
    accept = (a < b) & (p < q) & (u < v) & (x <= y) & (b < float("inf"))
    tl.store(Flag, accept.to(tl.int32))


class PhaseGuard:
    def __init__(self, base, record=None):
        self.base, self.record = base, record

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
                return SignGuard(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            stock = torch.empty_like(x)
            res = SignGuard(Observe(self.base, stock))[grid](
                x, idx, s, bounds, *args, **kw
            )
            empty = lambda shape, dt: torch.empty(shape, dtype=dt, device=x.device)
            exact = empty((n, d), torch.float64)
            alt = torch.empty_like(x)
            _propose[(n, d // 128, 1)](init, idx, s, bounds, alt, exact, *args, **kw)
            slots = torch.zeros((12, n, d), dtype=torch.int32, device=x.device)
            meta = empty((n, d), torch.int32)
            _group[(n, d // 128)](
                init, idx, s, bounds, slots, meta, m, n, d, stride, **kw
            )
            prob = empty((n, d), torch.float64)
            _posterior[(n * d // 128,)](
                s, slots, meta, stock, prob, alt, n * d, 128, **kw
            )
            ceiling = empty((d,), torch.float64)
            _ceiling[(d // 128,)](stock, exact, ceiling, n, d, **kw)
            offer = torch.empty_like(x)
            _project[(n, d // 128)](stock, exact, ceiling, prob, alt, offer, n, d, **kw)
            stat = empty((d // 128, 8), torch.float64)
            flag = empty((1,), torch.int32)
            _confirm[(d // 128,)](stock, exact, offer, x, stat, n, d, **kw)
            _choose[(1,)](stat, flag, d // 128, **kw)
            if self.record is not None:
                self.record.extend((meta, prob, alt, offer, stat, flag))
            _assign[(n * d // 128,)](x, offer, flag, **kw)
            return res

        return run
