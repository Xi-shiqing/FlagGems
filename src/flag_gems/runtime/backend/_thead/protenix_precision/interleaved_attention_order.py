"""Short interleaved BF16 heads with left-to-right scores and grouped TF32 value products."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne

from . import normalized_value_product as product
from . import packed_attention_precision as packed
from . import wide_probability_v2 as wide
from .normalized_value_product import stride4
from .spatial_gradual_exponent import constants, exponent
from .tf32_operand_exponents import _group


@triton.jit
def _probability(
    Q,
    K,
    BIAS,
    P,
    A,
    B,
    M: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    QS: tl.constexpr,
    KS: tl.constexpr,
    BS: tl.constexpr,
    MASK: tl.constexpr,
    BOOL: tl.constexpr,
    CAUSAL: tl.constexpr,
    T: tl.constexpr,
    W: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    pos = tl.arange(0, T)
    q = Q + head // H * QS[0] + (head % H) * QS[1] + row * QS[2]
    k = K + head // H * KS[0] + (head % H) * KS[1] + pos * KS[2]
    logits = tl.full((T,), 0.0, tl.float32)
    for channel in tl.static_range(D):
        x = tl.load(q + channel * QS[3]).to(tl.float32)
        y = tl.load(k + channel * KS[3], pos < N, 0.0).to(tl.float32)
        logits = tl.fma(x, y, logits)
    if MASK:
        ptr = BIAS + head // H * BS[0] + (head % H) * BS[1] + row * BS[2] + pos * BS[3]
        val = tl.load(ptr, pos < N, 0)
        if BOOL:
            logits = tl.where(val, logits, -float("inf"))
        else:
            logits += val.to(tl.float32)
    if CAUSAL:
        logits = tl.where(pos <= row, logits, -float("inf"))
    logits = tl.where(pos < N, logits, -float("inf"))
    peak = tl.max(logits, 0)
    safe = tl.where(peak == -float("inf"), 0.0, peak)
    numer = tl.where(pos < N, exponent(logits - safe, A, B), 0.0)
    lanes = tl.arange(0, W)
    total = tl.full((W,), 0.0, tl.float32)
    for j in tl.static_range(T // W):
        total += tl.gather(numer, j * W + lanes, 0)
    for i in tl.static_range(5):
        total += tl.gather(total, lanes ^ (W >> (i + 1)), 0)
    den = tl.sum(tl.where(lanes == 0, total, 0.0), 0)
    prob = tl.div_rn(numer, tl.where(peak == -float("inf"), 1.0, den))
    tl.store(P + (head * M + row) * N + pos, round_tf32_rne(prob, True), pos < N)


@triton.jit
def _value(
    P,
    V,
    Y,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    VS: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    head = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    inner = tl.arange(0, 32)
    vi = V + head // H * VS[0] + head % H * VS[1]
    acc = tl.full((R, C), 0.0, tl.float32)
    mass = tl.full((R, C), 0.0, tl.float32)
    for t in range(tl.cdiv(N, 32)):
        idx = t * 32 + inner
        p = tl.load(
            P + (head * M + row[:, None]) * N + idx[None, :],
            (row[:, None] < M) & (idx[None, :] < N),
            0.0,
        )
        v = tl.load(
            vi + idx[:, None] * VS[2] + col[None, :] * VS[3],
            (idx[:, None] < N) & (col[None, :] < D),
            0.0,
        ).to(tl.float32)
        acc = tl.dot(p, v, acc, allow_tf32=True)
        mass = tl.dot(p, tl.abs(v), mass, allow_tf32=True)
    radius = mass * ((2 * tl.cdiv(N, 4) + 16) * 1.1920928955078125e-7)
    near = (
        ((acc - radius).to(tl.bfloat16) != (acc + radius).to(tl.bfloat16))
        & (row[:, None] < M)
        & (col[None, :] < D)
    )
    out = Y + (head * M + row[:, None]) * D + col[None, :]
    tl.store(out, acc, (row[:, None] < M) & (col[None, :] < D))
    # Compact uncertain entries of the tile in registers before the ordered repair.
    ix = tl.arange(0, R * C)
    live = tl.reshape(near, (R * C,))
    count = tl.sum(live.to(tl.int32), 0)
    if count > 0:
        indices = tl.sort(tl.where(live, ix, R * C), descending=False)
        lane = tl.arange(0, 16)
        inner8 = tl.arange(0, 8)
        for wave in range(tl.cdiv(count, 16)):
            j = wave * 16 + lane
            address = tl.gather(indices, j, 0)
            r = tl.program_id(0) * R + address // C
            c = address % C
            value = tl.full((16,), 0.0, tl.float32)
            for block in range(tl.cdiv(N, 8)):
                k = block * 8 + inner8
                ok = (j[:, None] < count) & (k[None, :] < N)
                prob = tl.load(P + (head * M + r[:, None]) * N + k[None, :], ok, 0.0)
                val = tl.load(vi + k[None, :] * VS[2] + c[:, None] * VS[3], ok, 0.0).to(
                    tl.float32
                )
                value = _group(value, prob, val)
            tl.store(Y + (head * M + r) * D + c, value, j < count)


def calculate(q, k, v, mask, drop, causal, scale):
    h, m, d = q.shape[-3:]
    n, dv = v.shape[-2:]
    if scale != 1.0 or d > 32 or not 32 <= n <= 1024 or dv > 32:
        return product.calculate(q, k, v, mask, drop, causal, scale)
    bh = q.numel() // (m * d)
    shape = (*q.shape[:-1], n)
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        p = torch.empty(shape, device=q.device, dtype=torch.float32)
        y = torch.empty((*q.shape[:-1], dv), device=q.device, dtype=q.dtype)
        bias = q if mask is None else mask.expand(shape)
        a, b, ready = constants(q.device)
        torch.cuda.current_stream(q.device).wait_event(ready)
        _probability[(m, bh)](
            q,
            k,
            bias,
            p,
            a,
            b,
            m,
            n,
            h,
            d,
            stride4(q),
            stride4(k),
            stride4(bias),
            mask is not None,
            mask is not None and mask.dtype == torch.bool,
            causal,
            triton.next_power_of_2(n),
            32,
            num_warps=4,
            enable_fp_fusion=False,
        )
        _value[(triton.cdiv(m, 16), bh)](
            p,
            v,
            y,
            h,
            m,
            n,
            dv,
            stride4(v),
            16,
            max(16, triton.next_power_of_2(dv)),
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return y


@contextmanager
def install():
    with packed.install() as hits, patch.object(wide, "calculate", calculate):
        yield hits
