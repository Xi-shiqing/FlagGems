"""Mean-square prediction for a BF16 scatter with unordered simultaneous updates.

Average over same-slot permutations and one adjacent crossing. A whole wave
has seven boundaries. The prior for boundary k is k/64 (1..7) with 36/64
remaining for no crossing. Compare with the uniform prior 4/64 per boundary.
Apply only for a unique adjacent BF16 rounding that improves the FP64 error.
"""

import torch
import triton
import triton.language as tl

from .perm20 import _evaluate, _pack


@triton.jit
def _move(X, V, CODES, CHOICE, FLAGS, GAINS, VOTE, L: tl.constexpr, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    boundary = tl.program_id(1)
    active = tl.load(FLAGS + p) != 0
    if tl.max(active.to(tl.int32), 0) > 0:
        mass = tl.load(CODES + p) & 127
        order = tl.arange(0, 64)[:, None] + tl.zeros((64, B), tl.int32)
        live = order < mass[None, :]
        acc = tl.zeros((64, B), tl.float32)
        hold = tl.zeros((64, B), tl.float32)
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
            # Leave one contribution unprocessed until the next issue.
            flip = (boundary == slot) & (hold != 0.0) & (aa != 0.0)
            before = tl.where(flip, aa, hold)
            first = tl.where(flip, hold, aa)
            mid = tl.where(bb != 0.0, first, 0.0)
            tail = tl.where(cc != 0.0, bb, 0.0)
            hold = tl.where(cc != 0.0, cc, tl.where(bb != 0.0, bb, first))
            acc = (acc + before).to(tl.bfloat16).to(tl.float32)
            acc = (acc + mid).to(tl.bfloat16).to(tl.float32)
            acc = (acc + tail).to(tl.bfloat16).to(tl.float32)
        acc = (acc + hold).to(tl.bfloat16).to(tl.float32)
        x = tl.load(X + p).to(tl.float32)
        y = tl.load(CHOICE + p, mask=active, other=0.0).to(tl.float32)
        shift = y.to(tl.float64) - x.to(tl.float64)
        total = tl.sum(
            tl.where(live, acc.to(tl.float64) - x[None, :].to(tl.float64), 0.0), 0
        )
        gain = (2.0 * total - shift * mass) * shift
        vv = (acc == y[None, :]).to(tl.int32) - (acc == x[None, :]).to(tl.int32)
        votes = tl.sum(tl.where(live, vv, 0), 0)
        tl.store(GAINS + boundary * L + p, gain, mask=active)
        tl.store(VOTE + boundary * L + p, votes, mask=active)


@triton.jit
def _decide(X, T, CODES, CHOICE, FLAGS, GAINS, VOTE, L: tl.constexpr):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    active = tl.load(FLAGS + p) != 0
    if tl.max(active.to(tl.int32), 0) > 0:
        code = tl.load(CODES + p)
        x = tl.load(X + p).to(tl.float64)
        y = tl.load(CHOICE + p, mask=active, other=0.0).to(tl.float64)
        truth = tl.load(T + p, mask=active, other=0.0)
        idx = tl.arange(0, 8)
        ix = idx[:, None] * L + p[None, :]
        values = tl.load(GAINS + ix, mask=active[None, :], other=0.0)
        votes = tl.load(VOTE + ix, mask=active[None, :], other=0)
        base = tl.load(GAINS + p, mask=active, other=0.0)
        score = base * 64.0
        causal = base * 36.0 + tl.sum(values * idx[:, None], 0)
        alt = base * 32.0 + tl.sum(values, 0) * 4.0
        modal = 36 * tl.load(VOTE + p, mask=active, other=0) + tl.sum(
            votes * idx[:, None], 0
        )
        blended = causal + ((truth - x) * 2.0 - (y - x)) * (y - x) * (code & 127) * 4.0
        good = causal > 0.0
        flags = good.to(tl.int32) + 2 * (good & (alt > 0.0)).to(tl.int32)
        flags += 4 * (alt > 0.0).to(tl.int32) + 8 * (good & (score > 0.0)).to(tl.int32)
        flags += 16 * (causal >= 0.0).to(tl.int32) + 32 * (good & (score >= 0.0)).to(
            tl.int32
        )
        flags += 64 * (2.0 * causal > score).to(tl.int32) + 128 * (
            causal + alt > score
        ).to(tl.int32)
        flags += 256 * (blended > 0.0).to(tl.int32) + 512 * (good & (modal > 0)).to(
            tl.int32
        )
        flags += 1024 * (good & (score == 0.0)).to(tl.int32) + 2048 * (
            good & ((code & 256) > 0)
        ).to(tl.int32)
        valid = tl.max((~(tl.abs(values) < float("inf"))).to(tl.int32), 0) == 0
        tl.store(FLAGS + p, tl.where(active & valid, flags, 0))


@triton.jit
def _write(X, CHOICE, FLAGS, METHOD):
    p = tl.program_id(0) * 128 + tl.arange(0, 128)
    selected = (tl.load(FLAGS + p) & (1 << METHOD)) != 0
    tl.store(X + p, tl.load(CHOICE + p, mask=selected, other=0.0), mask=selected)


class Delay:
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
                or n * d * 176 > 128 * 1024**2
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

            def select(z, j):
                _write[(n * d // 128,)](z, picked, flags, j, **kw)
                return z

            if self.record is not None:
                self.record(codes, flags, x, [select(x.clone(), j) for j in range(12)])
            if self.method >= 0:
                select(x, self.method)

        return apply
