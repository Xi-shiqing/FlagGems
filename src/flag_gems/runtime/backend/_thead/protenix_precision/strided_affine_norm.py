"""Ordered affine normalization for strided input rows, loading from the original view."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .delta_norm import _device_constants, _inverse_sqrt


@triton.jit
def _forward(
    X,
    W,
    B,
    Y,
    TABLE,
    DELTA,
    M,
    EPS,
    N: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    STAGES: tl.constexpr,
    MODE: tl.constexpr,
    BF: tl.constexpr,
    H: tl.constexpr,
    WIDTH: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    lane = tl.arange(0, L)
    # A flat output row corresponds to (batch, height, width) in the input view.
    row_base = (
        (row // (H * WIDTH)) * S[0] + ((row // WIDTH) % H) * S[1] + (row % WIDTH) * S[2]
    )
    mu = tl.full((R, L), 0.0, tl.float32)
    m2 = tl.full((R, L), 0.0, tl.float32)
    count = tl.full((R, L), 0.0, tl.float32)
    for j in tl.static_range(triton.cdiv(N, V * L) * V):
        col = (j // V) * V * L + lane * V + j % V
        x = tl.load(
            X + row_base[:, None] + col[None, :] * S[3],
            (row[:, None] < M) & (col[None, :] < N),
            other=0.0,
        ).to(tl.float32)
        valid = col[None, :] < N
        delta = x - mu
        reciprocal = tl.load(TABLE + 1024 + j + 1)
        next_mu = tl.fma(delta, reciprocal, mu)
        m2 = tl.where(valid, tl.fma(delta, x - next_mu, m2), m2)
        mu = tl.where(valid, next_mu, mu)
        count += valid.to(tl.float32)
    for depth in tl.static_range(STAGES):
        perm = tl.broadcast_to((lane ^ (L >> (depth + 1)))[None, :], (R, L))
        other = tl.gather(mu, perm, 1)
        other_m2 = tl.gather(m2, perm, 1)
        other_count = tl.gather(count, perm, 1)
        total = count + other_count
        frac = other_count * tl.load(TABLE + 1024 + total.to(tl.int32))
        delta = other - mu
        m2 = tl.where(
            other_count > 0.0, m2 + tl.fma((delta * delta) * count, frac, other_m2), m2
        )
        mu = tl.where(other_count > 0.0, tl.fma(delta, frac, mu), mu)
        count = total
    var = tl.maximum(m2 * tl.load(TABLE + 1024 + count.to(tl.int32)), 0.0) + EPS
    inv = _inverse_sqrt(var, DELTA)
    for j in tl.static_range(triton.cdiv(N, V * L) * V):
        col = (j // V) * V * L + lane * V + j % V
        valid = (row[:, None] < M) & (col[None, :] < N)
        x = tl.load(X + row_base[:, None] + col[None, :] * S[3], valid, other=0.0).to(
            tl.float32
        )
        v = (x - mu) * inv
        if W is not None:
            w = tl.load(W + col, col < N, other=1.0).to(tl.float32)
            if BF:
                w = w.to(tl.bfloat16).to(tl.float32)
            if B is not None:
                b = tl.load(B + col, col < N, other=0.0).to(tl.float32)
                if BF:
                    b = b.to(tl.bfloat16).to(tl.float32)
                v = tl.fma(v, w[None, :], b[None, :])
            else:
                v = v * w[None, :]
        elif B is not None:
            b = tl.load(B + col, col < N, other=0.0).to(tl.float32)
            if BF:
                b = b.to(tl.bfloat16).to(tl.float32)
            v += b[None, :]
        tl.store(Y + row[:, None] * N + col[None, :], v, valid)


def supported(x, shape, w, b):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if not (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.layout == torch.strided
        and x.ndim in (3, 4)
        and not x.has_names()
        and not x.is_neg()
        and not x.is_contiguous()
        and 0 < x.numel() < 2**31
    ):
        return False
    d = x.shape[-1]
    span = sum((size - 1) * stride for size, stride in zip(x.shape, x.stride()))
    return (
        tuple(shape) == (d,)
        and d <= 2048
        and all(stride >= 0 for stride in x.stride())
        and span < 2**31
        and all(
            t is None
            or (
                t.shape == (d,)
                and t.device == x.device
                and t.dtype in (torch.bfloat16, torch.float32)
                and t.is_contiguous()
                and not t.has_names()
                and not t.is_neg()
            )
            for t in (w, b)
        )
    )


def compute(x, w, b, eps):
    m, n, d = x.shape[-3:]
    strides = (0,) * (4 - x.ndim) + tuple(x.stride())
    rows = x.numel() // d
    v = next(k for k in (8, 4, 2, 1) if d % k == 0)
    lanes = min(32, triton.next_power_of_2(d // v))
    with torch.cuda.device(x.device):
        table, delta, ready = _device_constants(x.device)
        torch.cuda.current_stream(x.device).wait_event(ready)
        y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _forward[(triton.cdiv(rows, 8),)](
            x,
            w,
            b,
            y,
            table,
            delta,
            rows,
            eps,
            d,
            v,
            lanes,
            8,
            lanes.bit_length() - 1,
            4,
            True,
            m,
            n,
            strides,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return y


@contextmanager
def install():
    from flag_gems.fused import protenix as backend

    original = backend.protenix_layer_norm
    calls = Counter()

    def norm(x, shape, w, b, eps):
        if not supported(x, shape, w, b):
            return original(x, shape, w, b, eps)
        calls[(tuple(x.shape), tuple(x.stride()))] += 1
        return compute(x, w, b, eps)

    with patch.object(backend, "protenix_layer_norm", norm):
        yield calls
