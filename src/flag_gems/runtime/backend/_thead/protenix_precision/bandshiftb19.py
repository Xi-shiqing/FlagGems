"""Track uncertainty in the scaling of the previous partial sum separately.
The sums are in FP32, so probability cast errors apply to PV only. Bound
changes to the normalization by the mass before rounding to BF16.
"""

import torch
import triton
import triton.language as tl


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
    KIND: tl.constexpr,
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
    weight = RM * ep * 4.0
    drift = tl.zeros((R, D), tl.float32)
    high = tl.zeros((R,), tl.float32)
    den_error = tl.zeros((R,), tl.float32)
    den_proxy = tl.zeros((R,), tl.float32)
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
        alpha = tl.exp2(maximum - safe)
        prob = tl.exp2(scores - safe[:, None])
        if KIND >= 2:
            # Include cancellation against the bias in the attention logits.
            ab = tl.dot(tl.abs(q), tl.trans(tl.abs(k))) * SCALE
            mag = ab + tl.abs(scores)
            large = tl.max(tl.where(scores >= safe[:, None] - 0.001, mag, 0.0), 1)
            old_high = high
            high = tl.where(maximum < safe - 0.001, large, tl.maximum(high, large))
            radius = WM * ep * prob * (1.0 + mag + high[:, None])
        else:
            radius = WM * ep * prob * (1.0 + tl.abs(safe[:, None]) + tl.abs(scores))
        radius = tl.where((prob > 0.0) & (prob < 1.0), radius, 0.0)
        lower = tl.maximum(0.0, prob - radius).to(tl.bfloat16).to(tl.float32)
        upper = tl.minimum(1.0, prob + radius).to(tl.bfloat16).to(tl.float32)
        err = upper - lower
        # Propagate a potentially changed weight only to channels whose final cast it can affect.
        av = tl.abs(v)
        cast = prob.to(q.dtype)
        # Every rescaling affects both the partial sum and its uncertainty.
        carry = acc * alpha[:, None]
        before = uncertain_mass * alpha[:, None] + (4.0 * RM * ep) * tl.abs(carry)
        if KIND >= 4:
            # Old PV and normalizer change together on a new running maximum.
            # Include near ties spanning the tile boundary and cancellation.
            close = tl.max(scores, 1) >= maximum - 0.001
            moved = (maximum < safe) | close
            change = tl.where(
                moved & (alpha > 0.0), WM * ep * (1.0 + old_high + high), 0.0
            )
            if KIND == 4 or KIND == 8:
                before = uncertain_mass * alpha[:, None] + (
                    4.0 * RM * ep + change[:, None]
                ) * tl.abs(carry)
            if KIND >= 6:
                den_error = (den_error + change * den_proxy) * alpha + tl.sum(radius, 1)
                den_proxy = den_proxy * alpha + tl.sum(prob, 1)
        if KIND % 2 == 1:
            tilt = upper + lower - 2.0 * cast.to(tl.float32)
            drift = tl.dot(tilt.to(q.dtype), v, drift * alpha[:, None])
            combined = tl.fma(cast.to(tl.float32), weight, 0.5 * err)
        else:
            combined = tl.fma(cast.to(tl.float32), weight, err)
        rounded = (combined.to(tl.uint32, bitcast=True) + 65535) & 0xFFFF0000
        mass = rounded.to(tl.float32, bitcast=True).to(q.dtype)
        uncertain_mass = tl.dot(mass, av, before)
        acc = tl.dot(cast, v, carry)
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
    inv = tl.div_rn(1.0, den)[:, None]
    out = acc * inv
    radius = uncertain_mass * inv + RM * ep * 16.0 * tl.abs(out)
    if KIND >= 6:
        radius += tl.abs(out) * (den_error[:, None] * inv)
    if KIND % 2 == 1:
        center = (0.5 * drift) * inv
        lo = out + tl.minimum(0.0, center - radius)
        hi = out + tl.maximum(0.0, center + radius)
        near = lo.to(tl.bfloat16) != hi.to(tl.bfloat16)
    else:
        near = _near_midpoint(out, radius) & (radius > 0.0)
    # One predicate per output channel. Include cancellation even when
    # the approximate output happens to round to zero.
    near = near | ((out == 0.0) & (radius > 0.0))
    flag = tl.sum(tl.where(near, 1 << d[None, :], 0).to(tl.int32), 1)
    tl.store(FLAGS + (group * S + r) * H + h, flag, r < S)
    tl.store(OUT + addr, out, r[:, None] < S)


def screen(q, k, v, mask, bias, scale, wm, rm, kind=0, r=64, warps=4, stages=1):
    b, g, n, h, d = q.shape
    assert (
        d == 32
        and q.numel() < 2**31
        and all(t.is_contiguous() for t in (q, k, v, mask, bias))
    )
    out = torch.empty_like(q)
    flags = torch.empty((b * g, n, h), dtype=torch.int32, device=q.device)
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
        kind,
        a,
        c,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=True,
    )
    return out, flags
