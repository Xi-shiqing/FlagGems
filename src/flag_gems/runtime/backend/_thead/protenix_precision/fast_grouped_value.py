"""Ordered TF32 accumulation of an FP32 probability matrix and BF16 values."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.tf32_precision import round_tf32_rne

from .attention_product_group import _group
from .normalized_value_product import stride4


@triton.jit
def _contract(
    P,
    V,
    Y,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    VS: tl.constexpr,
    PART: tl.constexpr,
    BLOCK: tl.constexpr,
):
    output = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    plane = tl.program_id(1)
    row = output // D
    col = output % D
    lanes = tl.arange(0, 8)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for tile in range(tl.cdiv(N, PART)):
        group_sum = tl.full((BLOCK,), 0.0, tl.float32)
        for group in range(tl.cdiv(PART, 8)):
            k = tile * PART + group * 8 + lanes
            live = (row[:, None] < M) & (k[None, :] < tl.minimum(N, (tile + 1) * PART))
            p = tl.load(P + (plane * M + row[:, None]) * N + k[None, :], live, 0.0)
            v = tl.load(
                V
                + plane // H * VS[0]
                + plane % H * VS[1]
                + k[None, :] * VS[2]
                + col[:, None] * VS[3],
                live,
                0.0,
            )
            group_sum = _group(group_sum, round_tf32_rne(p, True), v.to(tl.float32))
        acc += group_sum
    tl.store(Y + plane * M * D + output, acc, row < M)


def contract(prob, v, part):
    m, n = prob.shape[-2:]
    d = v.size(-1)
    heads = v.size(-3)
    planes = prob.numel() // (m * n)
    y = torch.empty((*prob.shape[:-1], d), dtype=v.dtype, device=v.device)
    _contract[(triton.cdiv(m * d, 32), planes)](
        prob.contiguous(),
        v,
        y,
        heads,
        m,
        n,
        d,
        stride4(v),
        part,
        32,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return y
