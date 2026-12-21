"""BF16 math attention with FP32 scores and a TF32 product of normalized probabilities."""

import math
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne, tf32_enabled_for_active_module

from . import wide_probability_v2 as wide_probability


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
    FQ: tl.constexpr,
    FK: tl.constexpr,
    TILE: tl.constexpr,
    DEPTH: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    head = tl.program_id(2)
    d = tl.arange(0, DEPTH)
    q = tl.load(
        Q
        + head // H * QS[0]
        + head % H * QS[1]
        + row[:, None] * QS[2]
        + d[None, :] * QS[3],
        (row[:, None] < M) & (d[None, :] < D),
        0,
    )
    k = tl.load(
        K
        + head // H * KS[0]
        + head % H * KS[1]
        + col[:, None] * KS[2]
        + d[None, :] * KS[3],
        (col[:, None] < N) & (d[None, :] < D),
        0,
    )
    if FQ == 1.0 and FK == 1.0:
        value = tl.dot(q, tl.trans(k), out_dtype=tl.float32)
    else:
        value = tl.dot(
            q.to(tl.float32) * FQ,
            tl.trans(k.to(tl.float32) * FK),
            out_dtype=tl.float32,
            input_precision="ieee",
        )
    tl.store(
        S + head * M * N + row[:, None] * N + col[None, :],
        value,
        (row[:, None] < M) & (col[None, :] < N),
    )


@triton.jit
def _weighted_value(
    P,
    V,
    Y,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    DV: tl.constexpr,
    VS: tl.constexpr,
    TILE: tl.constexpr,
    DEPTH: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    head = tl.program_id(1)
    col = tl.arange(0, DEPTH)
    inner = tl.arange(0, 32)
    acc = tl.full((TILE, DEPTH), 0.0, tl.float32)
    for block in range(tl.cdiv(N, 32)):
        idx = block * 32 + inner
        p = tl.load(
            P + head * M * N + row[:, None] * N + idx[None, :],
            (row[:, None] < M) & (idx[None, :] < N),
            0.0,
        )
        v = tl.load(
            V
            + head // H * VS[0]
            + head % H * VS[1]
            + idx[:, None] * VS[2]
            + col[None, :] * VS[3],
            (idx[:, None] < N) & (col[None, :] < DV),
            0.0,
        )
        acc = tl.dot(round_tf32_rne(p, True), v.to(tl.float32), acc, allow_tf32=True)
    tl.store(
        Y + head * M * DV + row[:, None] * DV + col[None, :],
        acc,
        (row[:, None] < M) & (col[None, :] < DV),
    )


def stride4(t):
    return t.stride() if t.ndim == 4 else (0, *t.stride())


def calculate(q, k, v, mask, drop, causal, scale):
    op = import_module("flag_gems.runtime.backend._thead.ops.sdpa_math")
    shape = (*q.shape[:-1], k.size(-2))
    heads = q.shape[-3]
    batchheads = math.prod(q.shape[:-2])
    m, d = q.shape[-2:]
    n, dv = v.shape[-2:]
    factor = d**-0.5 if scale is None else scale
    root = math.sqrt(abs(factor))
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        scratch = torch.empty(shape, dtype=torch.float32, device=q.device)
        y = torch.empty((*q.shape[:-1], dv), dtype=q.dtype, device=q.device)
        _scores[(triton.cdiv(m, 32), triton.cdiv(n, 32), batchheads)](
            q,
            k,
            scratch,
            heads,
            m,
            n,
            d,
            stride4(q),
            stride4(k),
            -root if factor < 0 else root,
            root,
            32,
            max(16, triton.next_power_of_2(d)),
            num_warps=4,
            num_stages=1,
        )
        bias = q if mask is None else mask.expand(shape)
        # Each softmax program reads and overwrites its own complete row.
        op._bias_softmax[(batchheads * m,)](
            scratch,
            bias,
            scratch,
            heads,
            m,
            n,
            stride4(bias),
            mask is not None,
            mask is not None and mask.dtype == torch.bool,
            causal,
            BLOCK=triton.next_power_of_2(n),
        )
        _weighted_value[(triton.cdiv(m, 32), batchheads)](
            scratch,
            v,
            y,
            heads,
            m,
            n,
            dv,
            stride4(v),
            32,
            max(16, triton.next_power_of_2(dv)),
            num_warps=4,
            num_stages=1,
        )
    return y


@contextmanager
def install():
    original = wide_probability.eligible

    def eligible(q, k, v, mask, drop, causal, scale, gqa):
        if (
            not original(q, k, v, mask, drop, causal, scale, gqa)
            or not tf32_enabled_for_active_module()
        ):
            return False
        if torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed():
            return False
        if max(q.size(-1), v.size(-1)) > 128 or math.prod(q.shape[:-2]) > 65535:
            return False
        return all(
            sum((n - 1) * s for n, s in zip(t.shape, t.stride())) < 2**31
            for t in (q, k, v) + (() if mask is None else (mask,))
        )

    with (
        patch.object(wide_probability, "calculate", calculate),
        patch.object(wide_probability, "eligible", eligible),
        wide_probability.install() as hits,
    ):
        yield hits
