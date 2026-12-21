"""Fast pass over flagged rows. Only clear a flag after a full in-range evaluation.

Recompute flagged attention rows with explicit grouping and signed exponential rounding.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .attention_fixed_fraction import expneg, inverse


@triton.jit
def regular(head, x, y):
    tl.static_assert(x.shape[1] == 16)
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    ae = a.to(tl.uint32, bitcast=True) & 0x7F800000
    be = b.to(tl.uint32, bitcast=True) & 0x7F800000
    he = tl.abs(head).to(tl.int32, bitcast=True) >> 23
    e = tl.maximum(
        tl.maximum((tl.max(ae + be, 1) >> 23).to(tl.int32) - 279, he - 152), -109
    )
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    terms = ((a * b) * scale[:, None]).to(tl.int32)
    carried = (head * scale).to(tl.int32)
    block = tl.sum(terms, 1)
    summed = block.to(tl.uint32) + carried.to(tl.uint32)
    # With opposite signs only the result decides. Equal signs
    # decide the true sign even on a wrapped addition.
    raw = summed.to(tl.int32, bitcast=True)
    neg = ((block & carried) | ((block | carried) & raw)) < 0
    magnitude = tl.where(neg, 0 - summed, summed).to(tl.uint32)
    value = libdevice.uint2float_rz(magnitude)
    return tl.where(neg, -value, value) * ((127 + e) << 23).to(tl.float32, bitcast=True)


@triton.jit
def regular_pv(head, x, y):
    tl.static_assert(x.shape[1] == 16)
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    ae = a.to(tl.uint32, bitcast=True) & 0x7F800000
    be = b.to(tl.uint32, bitcast=True) & 0x7F800000
    he = tl.abs(head).to(tl.int32, bitcast=True) >> 23
    # expneg gives either zero or a normal value in [2^-126,1].
    # V has passed the [2^-42,2^42) guard. For S<2^31 the PV carry
    # remains below 2^74, so the upper grid limit never applies.
    # Express both exponents in units biased by 279. The carry's grid
    # is he-152 and a product grid is ae+be-279.
    active = (ae != 0) & (be != 0)
    top = (tl.max(tl.where(active, ae + be, 0), 1) >> 23).to(tl.int32)
    grid = tl.maximum(top, he + 127)
    # A group of zero products must preserve the carry, including signed zero.
    # A subnormal carry always needs a full evaluation.
    bad = ((top > 0) & (grid < 159)) | (
        (he == 0) & (tl.abs(head).to(tl.int32, bitcast=True) != 0)
    )
    e = tl.maximum(grid, 159) - 279
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    terms = ((a * b) * scale[:, None]).to(tl.int32)
    carried = (head * scale).to(tl.int32)
    block = tl.sum(terms, 1)
    summed = block.to(tl.uint32) + carried.to(tl.uint32)
    # With opposite signs only the result decides. Equal signs
    # decide the true sign even on a wrapped addition.
    raw = summed.to(tl.int32, bitcast=True)
    neg = ((block & carried) | ((block | carried) & raw)) < 0
    magnitude = tl.where(neg, 0 - summed, summed).to(tl.uint32)
    value = libdevice.uint2float_rz(magnitude)
    out = tl.where(neg, -value, value) * ((127 + e) << 23).to(tl.float32, bitcast=True)
    return tl.where(top > 0, out, head), bad


@triton.jit
def regular_row(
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
    tl.static_assert(S < 2147483648 and EXACT_SFU and WIDE)
    r = tl.program_id(0)
    g = tl.program_id(1)
    h = tl.program_id(2)
    base = (g * S * H + h) * D
    stride = H * D
    flagpos = (g * S + r) * H + h
    if tl.load(FLAGS + flagpos) == 0:
        return
    if tl.load(BAD) != 0:
        return
    col = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    d = tl.arange(0, D)
    group = tl.arange(0, 16)
    acc = tl.full((D,), 0.0, tl.float32)
    denom = tl.full((4,), 0.0, tl.float32)
    maximum = -float("inf")
    padded = tl.cdiv(S, ALIGN) * ALIGN
    slow = tl.full((D,), 0, tl.int32)
    for tile in range(tl.cdiv(padded, 64)):
        yy = 64 * tile + col
        qk = tl.full((64,), 0.0, tl.float32)
        for block in tl.static_range(D // 16):
            kk = 16 * block + group
            q = tl.load(Q + base + r * stride + kk)
            k = tl.load(
                K + base + yy[:, None] * stride + kk[None, :], yy[:, None] < S, 0.0
            )
            qk = regular(qk, q[None, :], k)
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
        # Move the four contiguous probability groups to separate
        # vectors without a dynamic gather. Retain denominator order.
        left, right = tl.split(tl.trans(tl.reshape(prob, (2, 32))))
        p0, p1 = tl.split(tl.trans(tl.reshape(left, (2, 16))))
        p2, p3 = tl.split(tl.trans(tl.reshape(right, (2, 16))))
        parts = (p0, p1, p2, p3)
        subtotal = tl.full((4,), 0.0, tl.float32)
        for block in tl.static_range(4):
            j = 16 * block + group
            y = tl.trans(
                tl.load(
                    V + base + (tile * 64 + j[:, None]) * stride + d[None, :],
                    (tile * 64 + j[:, None]) < S,
                    0.0,
                )
            )
            chunk = parts[block]
            weights = chunk.to(tl.bfloat16)
            acc, bad_group = regular_pv(acc, weights[None, :], y)
            slow = slow | bad_group.to(tl.int32)
            lo, hi = tl.split(tl.trans(tl.reshape(chunk, (2, 8))))
            x0, x1 = tl.split(tl.reshape(lo, (4, 2)))
            x2, x3 = tl.split(tl.reshape(hi, (4, 2)))
            subtotal = (((subtotal + x0) + x1) + x2) + x3
        denom = tl.fma(denom, alpha, subtotal)
        maximum = top
    if tl.max(slow, 0) != 0:
        return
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
    tl.store(FLAGS + flagpos, 0)
