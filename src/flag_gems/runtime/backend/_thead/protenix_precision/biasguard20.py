"""Coherent BF16 residual repair for sorted index addition.

Use a single operator-local test of signed drift. For independent
symmetric residual signs the squared norm is the expected squared
signed sum. Trigger above three times that RMS. Within a signed
binade, all candidate steps have the same magnitude. Keep complete
gain classes in descending order while the absolute residual falls.
No reference arrays or model information participate in these kernels.
"""

import torch
import triton
import triton.language as tl

from .equalrow20 import _support
from .limited20 import Limited
from .shieldtie20 import Observe, _assign
from .stripes20 import _propose


@triton.jit
def _candidate(X, Z, A, T, F, ALT, GAIN, L: tl.constexpr):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    val = tl.load(X + p)
    base = tl.load(Z + p)
    y = tl.load(T + p)
    q = y.to(tl.float32).to(tl.bfloat16)
    hi = q.to(tl.uint16, bitcast=True).to(tl.int32)
    lo = base.to(tl.uint16, bitcast=True).to(tl.int32)
    take = (val == base) & (tl.load(F + p) >= 3) & (tl.abs(y) < float("inf"))
    take = take & (base == tl.load(A + p)) & (base == tl.load(A + L + p))
    found = (q == tl.load(A + 2 * L + p)) | (q == tl.load(A + 3 * L + p))
    found = found | (q == tl.load(A + 4 * L + p)) | (q == tl.load(A + 5 * L + p))
    take = take & found & (tl.abs(hi - lo) == 1) & ((hi >> 7) == (lo >> 7))
    e = val.to(tl.float64) - y
    delta = q.to(tl.float64) - val.to(tl.float64)
    g = -delta * (2.0 * e + delta)
    take = take & (g > 0.0) & (tl.abs(g) < float("inf"))
    tl.store(ALT + p, tl.where(take, q, val))
    tl.store(GAIN + p, tl.where(take, g, 0.0))


@triton.jit
def _prefix(X, T, ALT, GAIN, Y, N: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0)
    i = tl.program_id(1) * 128 + tl.arange(0, 128)
    p = r * D + i
    old = tl.load(X + p)
    g = tl.load(GAIN + p)
    if tl.sum((g > 0.0).to(tl.int32), 0) > 0:
        target = tl.load(ALT + p)
        direction = target.to(tl.float64) - old.to(tl.float64)
        code = old.to(tl.uint16, bitcast=True).to(tl.int32) >> 7
        residual = tl.zeros((128,), tl.float64)
        before = tl.zeros((128,), tl.int32)
        through = tl.zeros((128,), tl.int32)
        for t in range(N):
            off = t * D + i
            v = tl.load(X + off)
            group = (v.to(tl.uint16, bitcast=True).to(tl.int32) >> 7) == code
            residual += tl.where(group, v.to(tl.float64) - tl.load(T + off), 0.0)
            delta = tl.load(ALT + off).to(tl.float64) - v.to(tl.float64)
            merit = tl.load(GAIN + off)
            member = group & (delta == direction) & (merit > 0.0)
            before += (member & (merit > g)).to(tl.int32)
            through += (member & (merit >= g)).to(tl.int32)
        # Residual magnitude is convex in the number of accepted updates.
        # Compare adjacent feasible prefixes, taking the shorter in a tie.
        a = tl.abs(residual + before.to(tl.float64) * direction)
        b = tl.abs(residual + through.to(tl.float64) * direction)
        select = (g > 0.0) & (b < a)
        tl.store(Y + p, tl.where(select, target, old))


@triton.jit
def _energy(X, Y, T, S, N: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    i = b * 128 + tl.arange(0, 128)
    u = tl.zeros((128,), tl.float64)
    v = tl.zeros((128,), tl.float64)
    a = tl.zeros((128,), tl.float64)
    c = tl.zeros((128,), tl.float64)
    damaged = tl.zeros((128,), tl.int32)
    for r in range(N):
        p = r * D + i
        t = tl.load(T + p)
        old = tl.load(X + p).to(tl.float64) - t
        new = tl.load(Y + p).to(tl.float64) - t
        u += old
        v += new
        a += old * old
        c += new * new
        damaged += (~(tl.abs(new) <= tl.abs(old))).to(tl.int32)
    tl.store(S + 5 * b, tl.sum(u, 0))
    tl.store(S + 5 * b + 1, tl.sum(v, 0))
    tl.store(S + 5 * b + 2, tl.sum(a, 0))
    tl.store(S + 5 * b + 3, tl.sum(c, 0))
    tl.store(S + 5 * b + 4, tl.sum(damaged, 0).to(tl.float64))


@triton.jit
def _guard(S, FLAG, P: tl.constexpr, DIAGNOSTIC: tl.constexpr):
    i = tl.arange(0, 128)
    m = i < P
    v = tl.sum(tl.load(S + 5 * i, m, 0.0), 0)
    w = tl.sum(tl.load(S + 5 * i + 1, m, 0.0), 0)
    e = tl.sum(tl.load(S + 5 * i + 2, m, 0.0), 0)
    f = tl.sum(tl.load(S + 5 * i + 3, m, 0.0), 0)
    bad = tl.sum(tl.load(S + 5 * i + 4, m, 0.0), 0)
    valid = (bad == 0.0) & (e < float("inf")) & (f <= e) & (tl.abs(v) < float("inf"))
    if not DIAGNOSTIC:
        valid = valid & (v * v > 9.0 * e) & (w * w < v * v) & (f < e)
    tl.store(FLAG, valid.to(tl.int32))


class BiasGuard:
    def __init__(self, base, diagnostic=False):
        self.base = base
        self.diagnostic = diagnostic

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
                return Limited(self.base)[grid](x, idx, s, bounds, *args, **kw)
            init = x.clone()
            fixed = torch.empty_like(x)
            res = Limited(Observe(self.base, fixed))[grid](
                x, idx, s, bounds, *args, **kw
            )
            part = torch.empty((10, n, d), device=x.device, dtype=x.dtype)
            exact = torch.empty_like(x, dtype=torch.float64)
            support = torch.empty_like(x, dtype=torch.int32)
            _propose[(n, d // 128, 10)](init, idx, s, bounds, part, exact, *args, **kw)
            _support[(n, d // 128)](
                init, idx, s, bounds, support, m, n, d, stride, **kw
            )
            alt = torch.empty_like(x)
            gain = torch.empty_like(exact)
            proposal = x.clone()
            _candidate[(n * d // 128,)](
                x, fixed, part, exact, support, alt, gain, n * d, **kw
            )
            _prefix[(n, d // 128)](x, exact, alt, gain, proposal, n, d, **kw)
            stats = torch.empty((d // 128, 5), device=x.device, dtype=torch.float64)
            flag = torch.empty((1,), device=x.device, dtype=torch.int32)
            _energy[(d // 128,)](x, proposal, exact, stats, n, d, **kw)
            _guard[(1,)](stats, flag, d // 128, self.diagnostic, **kw)
            _assign[(n * d // 128,)](x, proposal, flag, **kw)
            return res

        return run
