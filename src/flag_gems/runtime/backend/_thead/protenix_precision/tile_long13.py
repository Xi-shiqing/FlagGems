"""Round long BF16 contractions in sixteen-term groups and refine uncertain casts."""

import triton
import triton.language as tl


@triton.jit
def _multiply(
    A,
    B,
    C,
    FLAGS,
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
        # At most 17 grid truncations per 16-way group, in units of
        # 2**-25 of the maximum. Separate the local and carried terms.
        tl.static_assert(BK == 16)
        budget += (
            7 * tl.maximum(tl.abs(short), product_bound)
            + 5 * product_bound
            + 4 * tl.abs(part)
        )
        updated = short + part
        z = updated - short
        tail = (short - (updated - z)) + (part - z)
        overshoot = ((tail < 0.0) & (updated > 0.0)) | ((tail > 0.0) & (updated < 0.0))
        short = (updated.to(tl.uint32, bitcast=True) - overshoot.to(tl.uint32)).to(
            tl.float32, bitcast=True
        )
    valid = (row[:, None] < M) & (col[None, :] < N)
    dest = row[:, None] * N + col[None, :]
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
