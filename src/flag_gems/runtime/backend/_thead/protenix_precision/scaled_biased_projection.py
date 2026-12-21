"""Accelerate sparse midpoint repair in long BF16 matrix products with feature bias."""

import torch
import triton
import triton.language as tl

from .interval_biased_kernel import _multiply
from .scaled_product_group import _aligned


@triton.jit
def _fix(
    A,
    B,
    C,
    F,
    BIAS,
    M,
    N,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    WINDOW: tl.constexpr,
    ROWS: tl.constexpr,
):
    start = tl.program_id(0) * WINDOW
    ix = tl.arange(0, WINDOW)
    flags = tl.load(F + start + ix, start + ix < M * N, 0).to(tl.int32)
    count = tl.sum(flags, 0)
    if count > 0:
        slots = tl.sort(tl.where(flags != 0, ix, WINDOW), descending=False)
        lane = tl.arange(0, ROWS)
        column = tl.arange(0, 16)
        for batch in range(tl.cdiv(count, ROWS)):
            pos = batch * ROWS + lane
            actual = start + tl.gather(slots, pos, 0)
            row = actual // N
            col = actual % N
            head = tl.full((ROWS,), 0.0, tl.float32)
            for step in range(tl.cdiv(K, 16)):
                kk = step * 16 + column
                live = (pos[:, None] < count) & (kk[None, :] < K)
                a = tl.load(A + row[:, None] * SA[0] + kk[None, :] * SA[1], live, 0.0)
                b = tl.load(B + kk[None, :] * SB[0] + col[:, None] * SB[1], live, 0.0)
                head = _aligned(head, a, b)
            bias = tl.load(BIAS + col, pos < count, 0.0).to(tl.float32)
            tl.store(C + actual, head + bias, pos < count)


def compute(a, b, bias, out, window=512, rows=32):
    m, k = a.shape
    n = b.size(1)
    if out is None:
        out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    flags = torch.empty_like(out, dtype=torch.uint8)
    _multiply[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        out,
        flags,
        bias,
        m,
        n,
        k,
        a.stride(),
        b.stride(),
        16,
        32,
        64,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    ax = a.contiguous()
    bx = b.T.contiguous().T
    _fix[(triton.cdiv(m * n, window),)](
        ax,
        bx,
        out,
        flags,
        bias,
        m,
        n,
        k,
        ax.stride(),
        bx.stride(),
        window,
        rows,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out, flags
