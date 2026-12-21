"""Conservative extension of strict BF16 rounding agreement.

Use the two-order comparison first. If they disagree, a legal correction
is still admissible when each individual affected feature has equal numbers
of positive and negative one-spacing shifts of equal magnitude. This leaves
the sum of that feature exactly unchanged and improves elementwise SSE.
"""

from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import resident_wave_scatter as wave
from .charge20 import _apply
from .delay20 import _decide, _move
from .fidelity20 import _cost
from .judged20 import _truth
from .perm20 import _evaluate, _pack


@triton.jit
def _balanced_channels(X, P, F, CONFLICT, N: tl.constexpr, D: tl.constexpr):
    # Each output feature can be checked independently. A sufficient
    # conservation test counts opposing equal-size corrections, so even
    # extreme exponent ranges do not rely on cancellation in a reduction.
    c = tl.program_id(0) * 8 + tl.arange(0, 8)
    which = tl.program_id(1)
    bit = tl.where(which == 0, 256, 2048)
    scale = tl.full((8,), float("inf"), tl.float32)
    peak = tl.zeros((8,), tl.float32)
    balance = tl.zeros((8,), tl.int32)
    for start in range(0, N, 64):
        r = start + tl.arange(0, 64)
        p = r[:, None] * D + c[None, :]
        use = (tl.load(F + p, r[:, None] < N, 0) & bit) != 0
        a = tl.load(X + p, mask=use, other=0.0).to(tl.float32)
        b = tl.load(P + p, mask=use, other=0.0).to(tl.float32)
        v = b - a
        delta = tl.abs(v)
        scale = tl.minimum(scale, tl.min(tl.where(use, delta, float("inf")), 0))
        peak = tl.maximum(peak, tl.max(delta, 0))
        balance += tl.sum((v > 0).to(tl.int32) - (v < 0).to(tl.int32), 0)
    bad = (balance != 0) | ((scale < float("inf")) & ((scale != peak) | (scale == 0.0)))
    if tl.max(bad.to(tl.int32), 0) != 0:
        tl.atomic_or(CONFLICT + which, 1, sem="relaxed")


@triton.jit
def _minimize(E, DEC, CONFLICT, TILES: tl.constexpr):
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
    improves = goodA & goodB
    useA = ((va > vb) & (ga >= gb)) | ((va == vb) & (ga > gb))
    useB = (vb >= va) & (gb >= ga)
    single = tl.where(useA, first, tl.where(useB, second, 0))
    margin = tl.where(improves, single, 0)
    reliable = tl.where(improves & useA, first, 0)
    keeps_a = goodA & (ga > 0.0) & (tl.load(CONFLICT) == 0)
    keeps_b = goodB & (gb > 0.0) & (tl.load(CONFLICT + 1) == 0)
    spare = tl.where(
        keeps_b & ((~keeps_a) | (gb >= ga)), second, tl.where(keeps_a, first, 0)
    )
    margin = tl.where(margin != 0, margin, spare)
    tl.store(DEC, first)
    tl.store(DEC + 1, second)
    tl.store(DEC + 2, margin)
    tl.store(DEC + 3, reliable)


class Paired:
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
            conflict = torch.zeros((2,), dtype=torch.int32, device=x.device)
            _balanced_channels[(d // 8, 2)](x, picked, flags, conflict, n, d, **kw)
            _minimize[(1,)](energy, decision, conflict, tiles, **kw)

            def select(z, j):
                _apply[(tiles,)](z, picked, flags, decision, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(4)])
            if self.method >= 0:
                select(x, self.method)

        return apply


def install(st, observer):
    op = Paired(wave._scatter, 2, observer)
    st.enter_context(patch.object(wave, "_scatter", op))
    return op
