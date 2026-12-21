"""Spatial FP32 softmax using strided lane sums and FP32 division."""

import torch
import triton
import triton.language as tl

from .spatial_gradual_exponent import constants, exponent


@triton.jit
def _forward(
    X,
    Y,
    A,
    B,
    N: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    STAGES: tl.constexpr,
    P: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    lane = tl.arange(0, W)
    base = row * N * H + head
    pos = tl.arange(0, P)
    logits = tl.load(X + base + pos * H, pos < N, -float("inf")).to(tl.float32)
    peak = tl.max(logits, 0)
    weight = tl.where(pos < N, exponent(logits - peak, A, B), 0.0)
    total = tl.full((W,), 0.0, tl.float32)
    for j in tl.static_range(P // W):
        total += tl.gather(weight, lane + j * W, 0)
    for stage in tl.static_range(STAGES):
        total += tl.gather(total, lane ^ (W >> (stage + 1)), 0)
    denom = tl.sum(tl.where(lane == 0, total, 0.0), 0)
    result = tl.div_rn(weight, denom)
    # Reconstruct tiny positive numerators in units of the smallest binary32 value.
    # The normal fast path uses rounded binary32 division.
    raw = weight.to(tl.int32, bitcast=True)
    small = (raw > 0) & (raw < (13 << 23))
    if tl.sum(small.to(tl.int32), 0) > 0:
        biased = (raw >> 23) & 255
        units = tl.where(
            biased == 0,
            raw & 8388607,
            (8388608 | (raw & 8388607)).to(tl.float64)
            * (1 << tl.minimum(12, tl.maximum(0, biased - 1))).to(tl.float64),
        )
        quotient = units / denom.to(tl.float64)
        under = small & (quotient < 8388608.0)
        low = tl.where(under, quotient, 0.0).to(tl.int32)
        rest = quotient - low.to(tl.float64)
        rounded = low + ((rest > 0.5) | ((rest == 0.5) & ((low & 1) != 0))).to(tl.int32)
        result = tl.where(under, rounded.to(tl.float32, bitcast=True), result)
    tl.store(Y + base + pos * H, result, pos < N)


def compute(x, out, mode=0):
    rows, length, inner = x.shape
    limit = min(length, 1024 // inner)
    stages = limit.bit_length() - 1
    a, b, ready = constants(x.device)
    torch.cuda.current_stream(x.device).wait_event(ready)
    _forward[(rows, inner)](
        x,
        out,
        a,
        b,
        length,
        inner,
        1 << stages,
        stages,
        triton.next_power_of_2(length),
        enable_fp_fusion=False,
    )
