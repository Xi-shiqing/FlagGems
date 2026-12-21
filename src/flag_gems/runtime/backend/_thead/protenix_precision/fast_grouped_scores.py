"""Compute query/key TF32 products using unnormalized-product exponents in each reduction group."""

import triton
import triton.language as tl

from .attention_product_group import _group


@triton.jit
def _scores(
    Q,
    K,
    S,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    plane = tl.program_id(1)
    output = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = output // N
    c = output % N
    lane = tl.arange(0, 8)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for step in range(tl.cdiv(D, 8)):
        inner = step * 8 + lane
        live = (r[:, None] < M) & (inner[None, :] < D)
        q = tl.load(
            Q
            + plane // H * QS[0]
            + plane % H * QS[1]
            + r[:, None] * QS[2]
            + inner[None, :] * QS[3],
            live,
            0.0,
        )
        k = tl.load(
            K
            + plane // H * KS[0]
            + plane % H * KS[1]
            + c[:, None] * KS[2]
            + inner[None, :] * KS[3],
            live,
            0.0,
        )
        # BF16 operands have fewer significand bits than TF32 and need no conversion rounding.
        acc = _group(acc, q.to(tl.float32), k.to(tl.float32))
    tl.store(S + plane * M * N + output, acc, r < M)
