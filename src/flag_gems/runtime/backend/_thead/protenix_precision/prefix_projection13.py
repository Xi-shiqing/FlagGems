"""Empirical 12:6 carry and product weighting, independently checked against full repair.

Screen BF16 casts with a sum of per-tile error estimates."""

import triton
import triton.language as tl


@triton.jit
def _project(
    A,
    B,
    C,
    BITS,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    r = tl.program_id(0) * BM + tl.arange(0, BM)
    c = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    magnitude = tl.full((BM, BN), 0, tl.float32)
    for p in range(tl.cdiv(K, BK)):
        k = p * BK + inner
        a = tl.load(
            A + r[:, None] * K + k[None, :], (r[:, None] < M) & (k[None, :] < K), 0.0
        )
        b = tl.load(
            B + c[:, None] * K + k[None, :], (c[:, None] < N) & (k[None, :] < K), 0.0
        )
        # Only the current prefix participates in this block's carry.
        magnitude += 2.0 * tl.abs(acc) + tl.dot(tl.abs(a), tl.trans(tl.abs(b)))
        acc = tl.dot(a, tl.trans(b), acc)
    abs_acc = tl.abs(acc)
    mid = ((abs_acc.to(tl.uint32, bitcast=True) & 0xFFFF0000) | 0x8000).to(
        tl.float32, bitcast=True
    )
    hi = abs_acc.to(tl.uint32, bitcast=True) >> 16
    prev = (((tl.maximum(hi, 1) - 1) << 16) | 0x8000).to(tl.float32, bitcast=True)
    distance = tl.minimum(tl.abs(abs_acc - mid), tl.abs(abs_acc - prev))
    tl.static_assert(BK == 32)
    band = 6 * (1.1920928955078125e-7 * 1.001)
    need = (magnitude > 0) & (distance <= magnitude * band)
    tl.store(C + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))
    lane = tl.arange(0, 32)
    bits = tl.sum(
        tl.reshape(need, (BM, BN // 32, 32)).to(tl.uint32) << lane[None, None, :], 2
    )
    word = tl.program_id(1) * (BN // 32) + tl.arange(0, BN // 32)
    tl.store(
        BITS + r[:, None] * (N // 32) + word[None, :],
        bits,
        (r[:, None] < M) & (word[None, :] < N // 32),
    )
