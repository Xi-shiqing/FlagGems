"""Guard a one-part coalescing decision with local, symmetric BF16 rounding evidence.

Both possible accumulations run on the device. Only differing rounded
elements require wide reference dot products. No host readback in dispatch.
"""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import onepiece19
from . import split_bf16_mm as base


@triton.jit
def _gain(
    A,
    B,
    LEFT,
    RIGHT,
    FLAG,
    OUT,
    DIFF,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
):
    p = tl.program_id(0)
    ids = p * R + tl.arange(0, R)
    mark = tl.load(FLAG + ids, ids < M * N, 0) != 0
    a0 = tl.load(LEFT + ids, mark, 0.0)
    b0 = tl.load(RIGHT + ids, mark, 0.0)
    aa = a0.to(tl.bfloat16)
    bb = b0.to(tl.bfloat16)
    different = mark & (aa != bb)
    if tl.sum(different.to(tl.int32), 0) > 0:
        use = different
        row = ids // N
        col = ids % N
        total = tl.zeros((R,), tl.float64)
        for i in range(tl.cdiv(K, W)):
            k = i * W + tl.arange(0, W)
            live = use[:, None] & (k[None, :] < K)
            a = tl.load(A + row[:, None] * SA + k[None, :], live, 0.0).to(tl.float64)
            b = tl.load(B + col[:, None] * SB + k[None, :], live, 0.0).to(tl.float64)
            total += tl.sum(a * b, 1)
        left = aa.to(tl.float64)
        right = bb.to(tl.float64)
        olderr = tl.abs(left - total)
        newerr = tl.abs(right - total)
        # Pack the two nonnegative counters exactly in an int64 word.
        w = tl.sum((different & (newerr < olderr)).to(tl.int32), 0).to(tl.int64)
        loss_count = tl.sum((different & (newerr > olderr)).to(tl.int32), 0).to(
            tl.int64
        )
        tl.store(DIFF + p, (loss_count << 32) + w)
    else:
        tl.store(DIFF + p, tl.full((), 0, tl.int64))


@triton.jit
def _sum(X, Y, L, B: tl.constexpr):
    p = tl.program_id(0)
    ix = p * B + tl.arange(0, B)
    x = tl.load(X + ix, ix < L, 0.0)
    tl.store(Y + p, tl.sum(x, 0))


@triton.jit
def _apply(LEFT, RIGHT, FLAG, OUT, DELTA, L, B: tl.constexpr):
    p = tl.program_id(0) * B + tl.arange(0, B)
    mark = tl.load(FLAG + p, p < L, 0) != 0
    pick = tl.load(DELTA)
    losses = pick >> 32
    wins = pick & 4294967295
    d = losses - wins
    pick = (d <= 0) | (d * d <= 4 * (losses + wins))
    a = tl.load(LEFT + p, mark, 0.0)
    b = tl.load(RIGHT + p, mark, 0.0)
    tl.store(OUT + p, tl.where(pick, b, a), mark)


def _total(d):
    while d.numel() > 1:
        y = d.new_empty((triton.cdiv(d.numel(), 256),))
        _sum[(y.numel(),)](
            d, y, d.numel(), 256, num_warps=4, num_stages=1, enable_fp_fusion=False
        )
        d = y
    return d


def calculate(a, b, c, old, target, record=None):
    m, k = a.shape
    n = b.size(1)
    assert 0 < m * n <= 524288 and c.is_contiguous() and c.dtype == torch.bfloat16
    flags = torch.empty((m, n), device=a.device, dtype=torch.uint8)
    base._fast[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    x = torch.empty_like(c, dtype=torch.float32)
    y = torch.empty_like(x)
    grid = (triton.cdiv(m * n, 16),)
    for out, span in ((x, old), (y, target)):
        base._correct[grid](
            a,
            b,
            out,
            flags,
            m,
            n,
            k,
            a.stride(0),
            b.stride(1),
            span,
            8,
            16,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    delta = torch.empty(grid, device=a.device, dtype=torch.int64)
    _gain[grid](
        a,
        b,
        x,
        y,
        flags,
        c,
        delta,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        16,
        32,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    delta = _total(delta)
    _apply[(triton.cdiv(m * n, 256),)](
        x,
        y,
        flags,
        c,
        delta,
        m * n,
        256,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if record is not None:
        audit(a, b, c, flags, x, y, old, target, delta, record)
    return c


def audit(a, b, c, flags, xf, yf, old, target, delta, record):
    # Cold diagnostics only. Independently check every marked scalar on CPU.
    p = flags.cpu().bool()
    old_result = c.new_empty(c.shape)
    m, k = a.shape
    n = b.size(1)
    grid = (triton.cdiv(m * n, 16),)
    before = old_result
    test = torch.empty_like(flags)
    base._fast[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        before,
        test,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    base._correct[grid](
        a,
        b,
        before,
        test,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        old,
        8,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    assert torch.equal(p, test.cpu().bool())
    before = before.cpu()
    actual = c.cpu()
    assert torch.equal(actual[~p], before[~p])
    x, y = [z.cpu()[p].double() for z in (xf, yf)]
    u, v = [z.bfloat16().double() for z in (x, y)]
    assert torch.equal(u, before[p].double())
    row, col = p.nonzero(as_tuple=True)
    a0 = a.detach().cpu().double().numpy()
    b0 = b.detach().cpu().double().T.numpy()
    z = torch.empty_like(x)
    for i in range(0, len(row), 2048):
        sl = slice(i, i + 2048)
        z[sl] = torch.from_numpy((a0[row[sl].numpy()] * b0[col[sl].numpy()]).sum(1))
    diff = u != v
    change = (y - x) * ((y - z) + (x - z))
    bfchange = (v - u) * ((v - z) + (u - z))
    raw = float(change[diff].sum())
    full = float(change.sum())
    rounded = float(bfchange.sum())
    won = int((diff & ((v - z).abs() < (u - z).abs())).sum())
    lost = int((diff & ((v - z).abs() > (u - z).abs())).sum())
    observed = int(delta.cpu().item())
    assert (observed >> 32, observed & 0xFFFFFFFF) == (lost, won), (observed, lost, won)
    accept = onepiece19.approve(lost, won)
    want = v if accept else u
    assert torch.equal(want, actual[p].double())
    record.append(
        dict(
            plan=[m, n, k, old, target],
            flagged=int(p.sum()),
            disputed=int(diff.sum()),
            won=won,
            lost=lost,
            accept=accept,
            changed=int((actual != before).sum()),
            raw_delta=raw,
            all_delta=full,
            rounded_delta=rounded,
        )
    )


@contextmanager
def install(observe=False, select=onepiece19.choose):
    old = base.compute
    count = Counter()
    records = [] if observe else None

    def call(a, b, c):
        m, k = a.shape
        n = b.size(1)
        active = base.partition(m, n, k)
        chosen = select(m, n, k)
        count[m, n, k, active, chosen] += 1
        if active == chosen:
            return old(a, b, c)
        return calculate(a, b, c, active, chosen, records)

    with patch.object(base, "compute", call):
        yield count, records
