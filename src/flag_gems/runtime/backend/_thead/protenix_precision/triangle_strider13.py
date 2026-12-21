"""Match the 64-key softmax tile recorded for native BF16 triangle attention."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from .attention_compact_sfu import constants
from .row_repair13 import repair_row as checked_row
from .row_shift13 import regular_row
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
    G: tl.constexpr,
    S: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
    R: tl.constexpr,
    T: tl.constexpr,
    MARGIN: tl.constexpr,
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
    absolute_mass = tl.zeros((R, D), tl.float32)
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
        radius = (
            3.814697265625e-6 * prob * (1.0 + tl.abs(safe[:, None]) + tl.abs(scores))
        )
        radius = tl.where((prob > 0.0) & (prob < 1.0), radius, 0.0)
        lower = tl.maximum(0.0, prob - radius).to(tl.bfloat16).to(tl.float32)
        upper = tl.minimum(1.0, prob + radius).to(tl.bfloat16).to(tl.float32)
        err = upper - lower
        # Propagate a potentially changed weight only to channels whose final cast it can affect.
        av = tl.abs(v)
        uncertain_mass = tl.dot(err.to(q.dtype), av, uncertain_mass * alpha[:, None])
        absolute_mass = tl.dot(prob.to(q.dtype), av, absolute_mass * alpha[:, None])
        acc = tl.dot(prob.to(q.dtype), v, acc * alpha[:, None])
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
    ep = 1.1920928955078125e-7
    radix = tl.cdiv(S, 16)
    radius = uncertain_mass * inv + MARGIN * ep * (
        (radix + 4.0) * absolute_mass * inv + 16.0 * tl.abs(out)
    )
    near = _near_midpoint(out, radius) & (radius > 0.0)
    flag = tl.max(near.to(tl.int32), 1) != 0
    tl.store(FLAGS + (group * S + r) * H + h, flag, r < S)
    tl.store(OUT + addr, out, r[:, None] < S)


@contextmanager
def install(routes):
    op = import_module("flag_gems.ops.triangle_attention")
    original = op._streaming_triangle_attention_forward_impl
    hits = Counter()

    def forward(q, k, v, bias1, bias2, *, precision, save_lse, scale=1.0):
        if (
            not q.is_cuda
            or q.dtype != torch.bfloat16
            or q.shape[-1] != 32
            or q.shape[2] <= 100
            or not (scale > 0.0)
            or save_lse
            or op._validate_precision(q, precision) != "none"
        ):
            return original(
                q,
                k,
                v,
                bias1,
                bias2,
                precision=precision,
                save_lse=save_lse,
                scale=scale,
            )
        # Budget a two-pass attention operator against the reported L2 capacity.
        # Include all input planes, output and one flag byte per query and head.
        gpu = torch.cuda.get_device_properties(q.device)
        capacity = max(
            int(getattr(gpu, name, 0) or 0)
            for name in ("l2_cache_size", "L2_cache_size")
        )
        footprint = (
            sum(
                t.numel() * t.element_size()
                for t in (q, k, v, bias1, bias2, q)
                if t is not None
            )
            + q.numel() // q.shape[-1]
        )
        fits = 0 < footprint <= capacity
        routes[(tuple(q.shape), footprint, capacity, fits)] += 1
        # Allow one complete operand plus one head of scratch. Charge the
        # full square for a trailing slice instead of treating it as a short
        # problem at the end of a longer reduction.
        b, g, n, h, d = q.shape
        resident = b * max(g, n) * n * (h + 1) * d * q.element_size()
        # For streaming data, require the same number of physical key
        # columns as the 32-key kernel. Avoid a second pass on extra padding.
        no_extra_keys = triton.cdiv(n, 32) * 32 == triton.cdiv(n, 64) * 64
        if not fits and not (0 < resident <= capacity and no_extra_keys):
            return original(
                q,
                k,
                v,
                bias1,
                bias2,
                precision=precision,
                save_lse=save_lse,
                scale=scale,
            )
        err = op._bnshd_triangle_attention_support_error(q, k, v, bias1, bias2)
        if err is not None:
            raise ValueError(err)
        q, k, v, bias1, bias2 = (a.contiguous() for a in (q, k, v, bias1, bias2))
        batch, groups, size, heads, depth = q.shape
        out = torch.empty_like(q)
        flags = torch.empty(
            (batch * groups, size, heads), dtype=torch.uint8, device=q.device
        )
        anchors, corr, event = constants(q.device)
        torch.cuda.current_stream(q.device).wait_event(event)
        _lane_forward[(triton.cdiv(size, 64), heads, batch * groups)](
            q,
            k,
            v,
            bias1,
            bias2,
            out,
            flags,
            groups,
            size,
            heads,
            depth,
            scale,
            64,
            64,
            1,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=True,
        )
        bad = torch.zeros(1, device=q.device, dtype=torch.int32)
        for a in (q, k, v):
            check_range[(triton.cdiv(a.numel(), 4096),)](
                a, bad, a.numel(), 4096, num_warps=4
            )
        regular_row[size, batch * groups, heads](
            q,
            k,
            v,
            bias2,
            bias1,
            out,
            flags,
            anchors,
            corr,
            bad,
            groups,
            size,
            heads,
            depth,
            scale,
            True,
            64,
            True,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        checked_row[size, batch * groups, heads](
            q,
            k,
            v,
            bias2,
            bias1,
            out,
            flags,
            anchors,
            corr,
            bad,
            groups,
            size,
            heads,
            depth,
            scale,
            True,
            64,
            True,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
        key = "inference_forward:" + "x".join(map(str, q.shape))
        op._PHYSICAL_FORWARD_CALLS += 1
        op._FORWARD_PRECISION_COUNTS["none"] = (
            op._FORWARD_PRECISION_COUNTS.get("none", 0) + 1
        )
        op._SHAPE_COUNTS[key] = op._SHAPE_COUNTS.get(key, 0) + 1
        hits[tuple(q.shape)] += 1
        return out, None

    with patch.object(op, "_streaming_triangle_attention_forward_impl", forward):
        yield hits
