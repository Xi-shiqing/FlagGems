"""Recompute flagged attention rows with explicit grouping and signed exponential rounding."""

import triton
import triton.language as tl

from .attention_fixed_fraction import expneg, inverse
from .group_rz13 import _aligned
from .vetted_group13 import regular


@triton.jit
def repair_row(
    Q,
    K,
    V,
    B,
    MASK,
    OUT,
    FLAGS,
    ANCHOR,
    CORR,
    BAD,
    G: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    EXACT_SFU: tl.constexpr,
    ALIGN: tl.constexpr,
    WIDE: tl.constexpr,
):
    r = tl.program_id(0)
    g = tl.program_id(1)
    h = tl.program_id(2)
    base = (g * S * H + h) * D
    stride = H * D
    flagpos = (g * S + r) * H + h
    if tl.load(FLAGS + flagpos) == 0:
        return
    fallback = tl.load(BAD) != 0
    col = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    d = tl.arange(0, D)
    group = tl.arange(0, 16)
    acc = tl.full((D,), 0.0, tl.float32)
    denom = tl.full((4,), 0.0, tl.float32)
    maximum = -float("inf")
    padded = tl.cdiv(S, ALIGN) * ALIGN
    for tile in range(tl.cdiv(padded, 64)):
        yy = 64 * tile + col
        qk = tl.full((64,), 0.0, tl.float32)
        for block in tl.static_range(D // 16):
            kk = 16 * block + group
            q = tl.load(Q + base + r * stride + kk)
            k = tl.load(
                K + base + yy[:, None] * stride + kk[None, :], yy[:, None] < S, 0.0
            )
            if fallback:
                qk = _aligned(qk, tl.broadcast_to(q[None, :], (64, 16)), k)
            else:
                qk = regular(qk, tl.broadcast_to(q[None, :], (64, 16)), k)
        bias = tl.load(B + (((g // G) * H + h) * S + r) * S + yy, yy < S, 0.0)
        mask_bias = tl.load(MASK + g * S + yy, yy < S, -1.0e9).to(tl.float32)
        score = tl.where(
            yy < padded,
            tl.fma(qk, SCALE, bias + mask_bias) * 1.4426950408889634,
            -float("inf"),
        )
        top = tl.maximum(maximum, tl.max(score, 0))
        safe = tl.where(top == -float("inf"), 0.0, top)
        if EXACT_SFU:
            alpha = expneg(maximum - safe, ANCHOR, CORR)
            prob = expneg(score - safe, ANCHOR, CORR)
        else:
            alpha = tl.exp2(maximum - safe)
            prob = tl.exp2(score - safe)
        acc = acc * alpha
        # The certified product grid starts at 2**-98. A small
        # rescaled carry needs the general implementation as well.
        if WIDE:
            bp = prob.to(tl.bfloat16).to(tl.float32)
            invalid_prob = tl.max(
                ((bp != 0.0) & (bp < 2.2737367544323206e-13)).to(tl.int32), 0
            )
            tiny = tl.max(
                ((acc != 0.0) & (tl.abs(acc) < 5.169878828456423e-26)).to(tl.int32), 0
            )
            general = fallback | (invalid_prob != 0) | (tiny != 0)
        else:
            general = True
        if general:
            for block in tl.static_range(4):
                j = 16 * block + group
                # Fetch adjacent value channels together, then put the reduction dimension last.
                y = tl.trans(
                    tl.load(
                        V + base + (tile * 64 + j[:, None]) * stride + d[None, :],
                        (tile * 64 + j[:, None]) < S,
                        0.0,
                    )
                )
                weights = tl.gather(prob, j, 0).to(tl.bfloat16)
                acc = _aligned(acc, tl.broadcast_to(weights[None, :], (D, 16)), y)
        else:
            for block in tl.static_range(4):
                j = 16 * block + group
                # Fetch adjacent value channels together, then put the reduction dimension last.
                y = tl.trans(
                    tl.load(
                        V + base + (tile * 64 + j[:, None]) * stride + d[None, :],
                        (tile * 64 + j[:, None]) < S,
                        0.0,
                    )
                )
                weights = tl.gather(prob, j, 0).to(tl.bfloat16)
                terms = tl.broadcast_to(weights[None, :], (D, 16))
                active = tl.max(((terms != 0.0) & (y != 0.0)).to(tl.int32), 1) != 0
                acc = tl.where(active, regular(acc, terms, y), acc)
        subtotal = tl.full((4,), 0.0, tl.float32)
        for j in tl.static_range(8):
            for side in tl.static_range(2):
                subtotal += tl.gather(prob, 8 * j + 2 * lane + side, 0)
        denom = tl.fma(denom, alpha, subtotal)
        maximum = top
    a = tl.sum(tl.where(lane == 0, denom, 0.0), 0)
    b = tl.sum(tl.where(lane == 1, denom, 0.0), 0)
    c = tl.sum(tl.where(lane == 2, denom, 0.0), 0)
    e = tl.sum(tl.where(lane == 3, denom, 0.0), 0)
    total = (a + b) + (c + e)
    if EXACT_SFU:
        inv = inverse(total, ANCHOR, CORR)
    else:
        inv = tl.div_rn(1.0, total)
    tl.store(OUT + base + r * stride + d, acc * inv)
