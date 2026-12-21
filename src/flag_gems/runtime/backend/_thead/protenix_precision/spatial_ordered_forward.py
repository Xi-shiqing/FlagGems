"""Spatial FP32 softmax using strided lane sums and FP32 division."""

import torch
import triton
import triton.language as tl

from .spatial_exponent import constants, exponent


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
    MODE: tl.constexpr,
):
    row = tl.program_id(0)
    head = tl.program_id(1)
    lane = tl.arange(0, W)
    base = row * N * H + head
    maximum = tl.full((W,), -float("inf"), tl.float32)
    for j in range(triton.cdiv(N, W)):
        i = lane + j * W
        a = tl.load(X + base + i * H, i < N, -float("inf")).to(tl.float32)
        maximum = tl.maximum(maximum, a)
    peak = tl.max(maximum, 0)
    total = tl.full((W,), 0.0, tl.float32)
    for j in range(triton.cdiv(N, W)):
        i = lane + j * W
        a = tl.load(X + base + i * H, i < N, -float("inf")).to(tl.float32)
        total += tl.where(i < N, exponent(a - peak, A, B), 0.0)
    for stage in tl.static_range(STAGES):
        total += tl.gather(total, lane ^ (W >> (stage + 1)), 0)
    for j in range(triton.cdiv(N, W)):
        i = lane + j * W
        a = tl.load(X + base + i * H, i < N, -float("inf")).to(tl.float32)
        tl.store(Y + base + i * H, tl.div_rn(exponent(a - peak, A, B), total), i < N)


def compute(x, out, mode=0):
    rows, length, inner = x.shape
    limit = min(length, 1024 // inner)
    stages = limit.bit_length() - 1
    a, b, ready = constants(x.device)
    torch.cuda.current_stream(x.device).wait_event(ready)
    _forward[(rows, inner)](
        x, out, a, b, length, inner, 1 << stages, stages, mode, enable_fp_fusion=False
    )
