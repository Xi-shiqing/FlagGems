"""Sparse correction of BF16 dot products with power-of-two rescaling."""

import triton
import triton.language as tl

from .scaled_product_group import _aligned


@triton.jit
def _repair_scaled(
    A,
    B,
    C,
    F,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SA: tl.constexpr,
    SB: tl.constexpr,
    PAGE: tl.constexpr,
    LANES: tl.constexpr,
    G: tl.constexpr,
    TILE: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    i = tl.arange(0, PAGE)
    pos = tl.program_id(0) * PAGE + i
    row = pos // N
    col = pos % N
    word = tl.load(F + (batch * M + row) * tl.cdiv(N, 32) + col // 32, row < M, 0).to(
        tl.uint32
    )
    flag = ((word >> (col % 32).to(tl.uint32)) & 1) != 0
    count = tl.sum(flag.to(tl.int32), 0)
    if count > 0:
        indices = tl.sort(tl.where(flag, i, PAGE))
        lane = tl.arange(0, LANES)
        group = tl.arange(0, G)
        residue: tl.constexpr = K % TILE
        padding: tl.constexpr = (-K) % G
        for block in range(tl.cdiv(count, LANES)):
            at = block * LANES + lane
            target = tl.program_id(0) * PAGE + tl.gather(indices, at, 0)
            r = target // N
            c = target % N
            head = tl.full((LANES,), 0.0, tl.float32)
            for j in range(tl.cdiv(K, G)):
                t = j * G + group
                k = tl.where(t < residue, t, t - padding)
                present = (t < residue) | (t >= residue + padding)
                valid = (at[:, None] < count) & present[None, :]
                x = tl.load(
                    A + batch * SA[0] + r[:, None] * SA[1] + k[None, :] * SA[2],
                    valid,
                    0.0,
                )
                y = tl.load(
                    B + batch * SB[0] + k[None, :] * SB[1] + c[:, None] * SB[2],
                    valid,
                    0.0,
                )
                head = _aligned(head, x, y)
            tl.store(C + batch * M * N + target, head, at < count)
