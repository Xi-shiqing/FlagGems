"""Hierarchical accumulation for the PPU streaming, output-only BF16 math SDPA."""

import math
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def _forward(
    Q,
    K,
    V,
    O,
    scale,
    M,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SO: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    SPAN: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    z = tl.program_id(1)
    b = z // H
    h = z % H
    d = tl.arange(0, BD)
    q = tl.load(
        Q + b * SQ[0] + h * SQ[1] + rows[:, None] * SQ[2] + d[None, :] * SQ[3],
        (rows < M)[:, None] & (d < D)[None, :],
        0.0,
    )
    max_all = tl.full((BM,), -float("inf"), tl.float32)
    norm_all = tl.zeros((BM,), tl.float32)
    acc_all = tl.zeros((BM, BD), tl.float32)
    log2e: tl.constexpr = 1.4426950408889634
    for base in range(0, N, SPAN):
        high = tl.full((BM,), -float("inf"), tl.float32)
        norm = tl.zeros((BM,), tl.float32)
        acc = tl.zeros((BM, BD), tl.float32)
        for start in range(base, tl.minimum(base + SPAN, N), BN):
            cols = start + tl.arange(0, BN)
            k = tl.load(
                K + b * SK[0] + h * SK[1] + cols[:, None] * SK[2] + d[None, :] * SK[3],
                (cols < N)[:, None] & (d < D)[None, :],
                0.0,
            )
            v = tl.load(
                V + b * SV[0] + h * SV[1] + cols[:, None] * SV[2] + d[None, :] * SV[3],
                (cols < N)[:, None] & (d < D)[None, :],
                0.0,
            )
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * scale
            s = tl.where((cols < N)[None, :], s, -float("inf"))
            mx = tl.maximum(high, tl.max(s, 1))
            mx = tl.where(mx == -float("inf"), 0.0, mx)
            f = tl.exp2((high - mx) * log2e)
            p = tl.exp2((s - mx[:, None]) * log2e)
            norm = norm * f + tl.sum(p, 1)
            acc = acc * f[:, None] + tl.dot(
                p.to(tl.bfloat16), v, input_precision="ieee"
            )
            high = mx
        # The two unnormalised sums must use a common exponent before merging.
        top = tl.maximum(max_all, high)
        a = tl.exp2((max_all - top) * log2e)
        c = tl.exp2((high - top) * log2e)
        norm_all = norm_all * a + norm * c
        acc_all = acc_all * a[:, None] + acc * c[:, None]
        max_all = top
    result = acc_all / tl.where(norm_all == 0.0, 1.0, norm_all)[:, None]
    tl.store(
        O + b * SO[0] + h * SO[1] + rows[:, None] * SO[2] + d[None, :] * SO[3],
        result,
        (rows < M)[:, None] & (d < D)[None, :],
    )


def forward(q, k, v, scale=None, bm=128, bn=64, span=4096, warps=4):
    batch, heads, m, d = q.shape
    n = k.size(2)
    assert span % bn == 0 and 0 < n < 2**30
    with torch.cuda.device(q.device):
        out = torch.empty_like(q)
        _forward[(triton.cdiv(m, bm), batch * heads)](
            q,
            k,
            v,
            out,
            d**-0.5 if scale is None else float(scale),
            m,
            n,
            heads,
            d,
            q.stride(),
            k.stride(),
            v.stride(),
            out.stride(),
            bm,
            bn,
            triton.next_power_of_2(d),
            span,
            num_warps=warps,
            num_stages=2,
        )
    return out


@contextmanager
def install():
    # _stream_output is entered only after the backend's complete layout,
    # dtype, dispatch, no-mask, no-dropout and autograd eligibility checks.
    op = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    orig = op._stream_output
    hits = Counter()

    def stream(query, key, value, scale):
        if (
            query.dtype == torch.bfloat16
            and 16 <= query.size(-1) <= 64
            and 32768 <= key.size(2) < 2**30
            and (scale is None or math.isfinite(scale))
        ):
            hits[tuple(query.shape), key.size(2)] += 1
            return forward(
                query, key, value, scale, bm=128 if query.size(-1) <= 32 else 64
            )
        return orig(query, key, value, scale)

    with patch.object(op, "_stream_output", stream):
        yield hits
