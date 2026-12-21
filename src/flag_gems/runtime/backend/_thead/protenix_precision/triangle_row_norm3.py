"""Centered normalization for channel-major and channel-last BF16 activations."""

import torch
import triton
import triton.language as tl

from .delta_norm import _device_constants, _inverse_sqrt


@triton.jit
def _get(X, row, col, M, W: tl.constexpr, PL, CH: tl.constexpr):
    off = row[:, None] * W + col[None, :]
    if CH:
        off = (row // PL * PL * W + row % PL)[:, None] + col[None, :] * PL
    return tl.load(X + off, (row[:, None] < M) & (col[None, :] < W), 0.0).to(tl.float32)


@triton.jit
def _merge(
    a, lane, R: tl.constexpr, L: tl.constexpr, INNER: tl.constexpr, LOG: tl.constexpr
):
    for i in tl.static_range(INNER):
        p = tl.broadcast_to((lane ^ (1 << (INNER - 1 - i)))[None, :], (R, L))
        a += tl.gather(a, p, 1)
    for i in tl.static_range(LOG - INNER):
        p = tl.broadcast_to((lane ^ (L >> (i + 1)))[None, :], (R, L))
        a += tl.gather(a, p, 1)
    return a


@triton.jit
def _kernel(
    X,
    WGT,
    B,
    Y,
    MU,
    INV,
    DELTA,
    M,
    PL,
    EPS,
    W: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    CH: tl.constexpr,
    INNER: tl.constexpr,
    LOG: tl.constexpr,
    NATIVE: tl.constexpr,
    STATS: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, L)
    u = tl.full((R, L), 0.0, tl.float32)
    for j in tl.static_range(64 // L):
        col = lane + j * L if CH else lane * (64 // L) + j
        ac = tl.full((R, L), 0.0, tl.float32)
        for tile in tl.static_range(triton.cdiv(W, 64)):
            ac += _get(X, row, col + tile * 64, M, W, PL, CH)
        u += ac
    summed = _merge(u, lane, R, L, INNER, LOG)
    if NATIVE:
        u = tl.inline_asm_elementwise(
            "div.full.f32 $0,$1,$2;",
            constraints="=f,f,f",
            args=[summed, tl.full((R, L), W, tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        u = summed / W
    q = tl.full((R, L), 0.0, tl.float32)
    for j in tl.static_range(64 // L):
        # For a single tile the fused reduction starts with a rounded square
        # from the second register, followed by the first register in FMA.
        ix = (1 - j if j < 2 else j) if W <= 64 and 64 // L > 1 else j
        col = lane + ix * L if CH else lane * (64 // L) + ix
        if W <= 64:
            v = tl.where(
                col[None, :] < W,
                _get(X, row, col, M, W, PL, CH) - u,
                u.to(tl.bfloat16).to(tl.float32) - u,
            )
            q = tl.fma(v, v, q)
        else:
            ac = tl.full((R, L), 0.0, tl.float32)
            for tile in tl.static_range(triton.cdiv(W, 64)):
                order = (
                    (1 - tile if tile < 2 else tile)
                    if W <= 128 and (not CH or L == 32)
                    else tile
                )
                ch = col + 64 * order
                v = tl.where(
                    ch[None, :] < W,
                    _get(X, row, ch, M, W, PL, CH) - u,
                    u.to(tl.bfloat16).to(tl.float32) - u,
                )
                ac = tl.fma(v, v, ac)
            q += ac
    summed_var = _merge(q, lane, R, L, INNER, LOG)
    if NATIVE:
        divided = tl.inline_asm_elementwise(
            "div.full.f32 $0,$1,$2;",
            constraints="=f,f,f",
            args=[summed_var, tl.full((R, L), W, tl.float32)],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        divided = summed_var / W
    var = divided + EPS
    if NATIVE:
        inv = tl.inline_asm_elementwise(
            "rsqrt.approx.ftz.f32 $0, $1;",
            constraints="=f,f",
            args=[var],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    else:
        inv = _inverse_sqrt(var, DELTA)
    if STATS:
        tl.store(MU + row, tl.sum(tl.where(lane[None, :] == 0, u, 0.0), 1), row < M)
        tl.store(INV + row, tl.sum(tl.where(lane[None, :] == 0, inv, 0.0), 1), row < M)
    for j in tl.static_range(triton.cdiv(W, L)):
        col = lane + j * L
        x = _get(X, row, col, M, W, PL, CH)
        w = tl.load(WGT + col, col < W, 0.0).to(tl.float32)
        b = tl.load(B + col, col < W, 0.0).to(tl.float32)
        y = tl.fma((x - u) * inv, w[None, :], b[None, :])
        tl.store(
            Y + row[:, None] * W + col[None, :],
            y,
            (row[:, None] < M) & (col[None, :] < W),
        )


def compute(x, weight, bias, eps, *, native=False, stats=False):
    width = x.size(-1)
    rows = x.numel() // width
    plane = x.size(-3) * x.size(-2)
    first = not x.is_contiguous()
    lanes = (32 if plane % 16 == 0 else 4) if first else 8
    inner = min(2, lanes.bit_length() - 1) if first else lanes.bit_length() - 1
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    mu = torch.empty(rows, device=x.device, dtype=torch.float32) if stats else y
    inv = torch.empty_like(mu) if stats else y
    delta = None
    if not native:
        _, delta, ready = _device_constants(x.device)
        torch.cuda.current_stream(x.device).wait_event(ready)
    _kernel[(triton.cdiv(rows, 8),)](
        x,
        weight,
        bias,
        y,
        mu,
        inv,
        delta,
        rows,
        plane,
        eps,
        width,
        lanes,
        8,
        first,
        inner,
        lanes.bit_length() - 1,
        native,
        stats,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return (y, mu, inv) if stats else y
