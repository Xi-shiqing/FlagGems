"""Pack one 32-bit mask per attention row. Recompute QK once per uncertain
row and then only the V columns selected by the mask. Overflow rows and
exceptional values use the existing full-width repairs.

Share the absolute V product across the two sources of rounding error.

The first term is the possible change after rounding P to BF16. The
second covers drift of the PV carry relative to the accumulated mass.
Both multiply |V|, then receive the same online softmax rescaling.
Round the sum of the two nonnegative coefficients up before the dot.
This approximates a reference-specific error band, not an exact bound.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from .attention_compact_sfu import constants
from .attention_fixed_fraction import expneg, inverse
from .row_repair13 import repair_row as checked_row
from .row_shift13 import regular, regular_pv, regular_row
from .vetted_group13 import check_range


@triton.jit
def _near_midpoint(x, radius):
    mag = tl.abs(x)
    bits = mag.to(tl.uint32, bitcast=True)
    upper = (bits & 0xFFFF0000) | 0x8000
    lower = ((tl.maximum(bits >> 16, 1) - 1) << 16) | 0x8000
    distance = tl.minimum(
        tl.abs(mag - upper.to(tl.float32, bitcast=True)),
        tl.abs(mag - lower.to(tl.float32, bitcast=True)),
    )
    return (mag > 0.0) & (distance <= radius)


@triton.jit
def _lane_forward(
    Q,
    K,
    V,
    B1,
    B2,
    OUT,
    FLAGS,
    WM,
    RM,
    G: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    SFU: tl.constexpr,
    ANCHOR,
    CORR,
):
    h = tl.program_id(1)
    group = tl.program_id(2)
    batch = group // G
    r = tl.program_id(0) * R + tl.arange(0, R)
    d = tl.arange(0, D)
    addr = ((group * S + r[:, None]) * H + h) * D + d[None, :]
    q = tl.load(Q + addr, r[:, None] < S, 0.0)
    maximum = tl.full((R,), -float("inf"), tl.float32)
    partial = tl.zeros((R, 4), tl.float32)
    acc = tl.zeros((R, D), tl.float32)
    uncertain_mass = tl.zeros((R, D), tl.float32)
    ep = 1.1920928955078125e-7
    weight = RM * ep * (tl.cdiv(S, 16) + 4.0)
    for tile in range(tl.cdiv(S, T)):
        col = tile * T + tl.arange(0, T)
        ix = ((group * S + col[:, None]) * H + h) * D + d[None, :]
        k = tl.load(K + ix, col[:, None] < S, 0.0)
        v = tl.load(V + ix, col[:, None] < S, 0.0)
        valid = (r[:, None] < S) & (col[None, :] < S)
        mask = tl.load(B1 + group * S + col, col < S, -1.0e9).to(tl.float32)
        bias = tl.load(
            B2 + ((batch * H + h) * S + r[:, None]) * S + col[None, :], valid, 0.0
        ).to(tl.float32)
        scores = (
            tl.fma(tl.dot(q, tl.trans(k)), SCALE, bias + mask[None, :])
            * 1.4426950408889634
        )
        scores = tl.where(col[None, :] < S, scores, -1.0e9 * 1.4426950408889634)
        scores = tl.where(r[:, None] < S, scores, -float("inf"))
        top = tl.maximum(maximum, tl.max(scores, 1))
        safe = tl.where(top == -float("inf"), 0.0, top)
        if SFU:
            alpha = expneg(maximum - safe, ANCHOR, CORR)
            prob = expneg(scores - safe[:, None], ANCHOR, CORR)
        else:
            alpha = tl.exp2(maximum - safe)
            prob = tl.exp2(scores - safe[:, None])
        radius = (
            WM
            * 1.1920928955078125e-7
            * prob
            * (1.0 + tl.abs(safe[:, None]) + tl.abs(scores))
        )
        radius = tl.where((prob > 0.0) & (prob < 1.0), radius, 0.0)
        lower = tl.maximum(0.0, prob - radius).to(tl.bfloat16).to(tl.float32)
        upper = tl.minimum(1.0, prob + radius).to(tl.bfloat16).to(tl.float32)
        err = upper - lower
        # Propagate a potentially changed weight only to channels whose final cast it can affect.
        av = tl.abs(v)
        cast = prob.to(q.dtype)
        combined = tl.fma(cast.to(tl.float32), weight, err)
        rounded = (combined.to(tl.uint32, bitcast=True) + 65535) & 0xFFFF0000
        mass = rounded.to(tl.float32, bitcast=True).to(q.dtype)
        uncertain_mass = tl.dot(mass, av, uncertain_mass * alpha[:, None])
        acc = tl.dot(cast, v, acc * alpha[:, None])
        tile_sum = tl.full((R, 4), 0.0, tl.float32)
        left, right = tl.split(tl.permute(tl.reshape(prob, (R, 2, 32)), (0, 2, 1)))
        j0, j1 = tl.split(tl.permute(tl.reshape(left, (R, 2, 16)), (0, 2, 1)))
        j2, j3 = tl.split(tl.permute(tl.reshape(right, (R, 2, 16)), (0, 2, 1)))
        quarters = (j0, j1, j2, j3)
        for i in tl.static_range(4):
            lo, hi = tl.split(tl.permute(tl.reshape(quarters[i], (R, 2, 8)), (0, 2, 1)))
            p0, p1 = tl.split(tl.reshape(lo, (R, 4, 2)))
            p2, p3 = tl.split(tl.reshape(hi, (R, 4, 2)))
            tile_sum = (((tile_sum + p0) + p1) + p2) + p3
        partial = tl.fma(partial, alpha[:, None], tile_sum)
        maximum = top
    lanes = tl.arange(0, 4)
    a = tl.sum(tl.where(lanes[None, :] == 0, partial, 0.0), 1)
    b = tl.sum(tl.where(lanes[None, :] == 1, partial, 0.0), 1)
    c = tl.sum(tl.where(lanes[None, :] == 2, partial, 0.0), 1)
    e = tl.sum(tl.where(lanes[None, :] == 3, partial, 0.0), 1)
    den = (a + b) + (c + e)
    if SFU:
        inv = inverse(den, ANCHOR, CORR)[:, None]
    else:
        inv = tl.div_rn(1.0, den)[:, None]
    out = acc * inv
    radius = uncertain_mass * inv + RM * ep * 16.0 * tl.abs(out)
    near = _near_midpoint(out, radius) & (radius > 0.0)
    tl.static_assert(D == 32)
    flag = tl.sum(tl.where(near, 1 << d[None, :], 0).to(tl.int32), 1)
    tl.store(FLAGS + (group * S + r) * H + h, flag, r < S)
    tl.store(OUT + addr, out, r[:, None] < S)


def screen(q, k, v, mask, bias, scale, wm, rm, sfu=False, r=64, warps=4, stages=1):
    b, g, n, h, d = q.shape
    assert (
        d == 32
        and q.numel() < 2**31
        and all(t.is_contiguous() for t in (q, k, v, mask, bias))
    )
    out = torch.empty_like(q)
    flags = torch.empty((b * g, n, h), dtype=torch.int32, device=q.device)
    if sfu:
        a, c, ev = constants(q.device)
        torch.cuda.current_stream(q.device).wait_event(ev)
    else:
        a = c = q
    _lane_forward[(triton.cdiv(n, r), h, b * g)](
        q,
        k,
        v,
        mask,
        bias,
        out,
        flags,
        float(wm),
        float(rm),
        g,
        n,
        h,
        d,
        scale,
        r,
        64,
        sfu,
        a,
        c,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=True,
    )
    return out, flags


@triton.jit
def sparse_row(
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
    COUNT: tl.constexpr,
):
    tl.static_assert(S < 2147483648 and EXACT_SFU and WIDE)
    r = tl.program_id(0)
    g = tl.program_id(1)
    h = tl.program_id(2)
    base = (g * S * H + h) * D
    stride = H * D
    flagpos = (g * S + r) * H + h
    remaining = tl.load(FLAGS + flagpos).to(tl.uint32)
    if remaining == 0:
        return
    if tl.load(BAD) != 0:
        return
    col = tl.arange(0, 64)
    lane = tl.arange(0, 4)
    choice = tl.arange(0, COUNT)
    d = tl.full((COUNT,), 0, tl.int32)
    extent = 0
    for rank in tl.static_range(COUNT):
        low = remaining & (0xFFFFFFFF - remaining + 1)
        which = 31 - libdevice.clz(tl.maximum(low, 1).to(tl.int32, bitcast=True))
        d = tl.where(choice == rank, which.to(tl.int32), d)
        extent += tl.where(remaining != 0, 1, 0)
        remaining = remaining & (remaining - 1)
    if remaining != 0:
        return
    group = tl.arange(0, 16)
    acc = tl.full((COUNT,), 0.0, tl.float32)
    denom = tl.full((4,), 0.0, tl.float32)
    maximum = -float("inf")
    padded = tl.cdiv(S, ALIGN) * ALIGN
    slow = tl.full((COUNT,), 0, tl.int32)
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
    tl.store(OUT + base + r * stride + d, acc * inv, choice < extent)
    tl.store(FLAGS + flagpos, 0)


def repair(q, k, v, mask, bias, scale, out, flags, count=4):
    b, g, n, h, d = q.shape
    anchors, corr, event = constants(q.device)
    torch.cuda.current_stream(q.device).wait_event(event)
    bad = torch.zeros(1, device=q.device, dtype=torch.int32)
    for a in (q, k, v):
        check_range[(triton.cdiv(a.numel(), 4096),)](
            a, bad, a.numel(), 4096, num_warps=4
        )
    if count:
        sparse_row[n, b * g, h](
            q,
            k,
            v,
            bias,
            mask,
            out,
            flags,
            anchors,
            corr,
            bad,
            g,
            n,
            h,
            d,
            scale,
            True,
            64,
            True,
            count,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    regular_row[n, b * g, h](
        q,
        k,
        v,
        bias,
        mask,
        out,
        flags,
        anchors,
        corr,
        bad,
        g,
        n,
        h,
        d,
        scale,
        True,
        64,
        True,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    checked_row[n, b * g, h](
        q,
        k,
        v,
        bias,
        mask,
        out,
        flags,
        anchors,
        corr,
        bad,
        g,
        n,
        h,
        d,
        scale,
        True,
        64,
        True,
        num_warps=1,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out
