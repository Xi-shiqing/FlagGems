"""Round long BF16 contractions in sixteen-term groups and refine uncertain casts."""

import torch
import triton
import triton.language as tl

from .packed_group_bits import _aligned


@triton.jit
def _multiply(
    A,
    B,
    C,
    FLAGS,
    BIAS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    BK: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.program_id(1) * T + tl.arange(0, T)
    ks = tl.arange(0, BK)
    short = tl.zeros((R, T), tl.float32)
    budget = tl.zeros((R, T), tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + ks
        x = tl.load(
            A + row[:, None] * SA[0] + k[None, :] * SA[1],
            (row[:, None] < M) & (k[None, :] < K),
            0.0,
        )
        y = tl.load(
            B + k[:, None] * SB[0] + col[None, :] * SB[1],
            (k[:, None] < K) & (col[None, :] < N),
            0.0,
        )
        part = tl.dot(x, y)
        product_bound = (
            tl.max(tl.abs(x).to(tl.float32), 1)[:, None]
            * tl.max(tl.abs(y).to(tl.float32), 0)[None, :]
        )
        # Alignment may discard a low bit from each product and the carried sum.
        # Bound cancellation with the operands even when the tile sum is small.
        budget += (BK + 2) * tl.maximum(tl.abs(short), product_bound) + 2 * tl.abs(part)
        updated = short + part
        z = updated - short
        tail = (short - (updated - z)) + (part - z)
        overshoot = ((tail < 0.0) & (updated > 0.0)) | ((tail > 0.0) & (updated < 0.0))
        short = (updated.to(tl.uint32, bitcast=True) - overshoot.to(tl.uint32)).to(
            tl.float32, bitcast=True
        )
    valid = (row[:, None] < M) & (col[None, :] < N)
    dest = row[:, None] * N + col[None, :]
    bias = tl.load(BIAS + col, col < N, 0.0).to(tl.float32)
    budget += tl.abs(short) + tl.abs(bias)[None, :]
    short = short + bias[None, :]
    mag = tl.abs(short)
    mid = ((mag.to(tl.uint32, bitcast=True) & 0xFFFF0000) | 0x8000).to(
        tl.float32, bitcast=True
    )
    # The spacing below a power of two is half the spacing above it.
    hi = mag.to(tl.uint32, bitcast=True) >> 16
    low_mid = ((tl.maximum(hi, 1) - 1) << 16 | 0x8000).to(tl.float32, bitcast=True)
    distance = tl.minimum(tl.abs(mag - mid), tl.abs(mag - low_mid))
    radius = budget * (1.1920928955078125e-7 * 1.001)
    tl.store(C + dest, short, valid)
    tl.store(FLAGS + dest, (distance <= radius) & (budget > 0.0), valid)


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


def compute(a, b, bias, out):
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
    _fix[(triton.cdiv(m * n, 1024),)](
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
        1024,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out, flags
