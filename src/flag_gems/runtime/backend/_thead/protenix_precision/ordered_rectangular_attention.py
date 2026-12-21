"""Math attention with FP32 weights and an uninterrupted stream of TF32 product groups."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from . import normalized_value_product as math_product
from . import wide_probability_v2 as wide
from .rectangular_value_reduction import contract
from .spatial_gradual_exponent import constants
from .spatial_vector_forward import _forward


@triton.jit
def _apply_bias(
    S,
    MASK,
    EMPTY,
    H: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
    BS: tl.constexpr,
    IS_BOOL: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    plane = row // M
    col = tl.arange(0, BLOCK)
    x = tl.load(S + row * N + col, col < N, -float("inf"))
    if HAS_MASK:
        offset = plane // H * BS[0] + plane % H * BS[1] + row % M * BS[2] + col * BS[3]
        mask = tl.load(MASK + offset, col < N, 0)
        if IS_BOOL:
            x = tl.where(mask, x, -float("inf"))
        else:
            x = x + mask.to(tl.float32)
    empty = tl.sum(((col < N) & (x != -float("inf"))).to(tl.int32), 0) == 0
    tl.store(S + row * N + col, tl.where(empty, 0.0, x), col < N)
    tl.store(EMPTY + row, empty)


@triton.jit
def _zero_masked(P, EMPTY, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(EMPTY + row) != 0:
        col = tl.arange(0, BLOCK)
        tl.store(P + row * N + col, 0.0, col < N)


def calculate(q, k, v, mask, drop, causal, scale):
    m, d = q.shape[-2:]
    n = k.size(-2)
    h = q.size(-3)
    bh = math.prod(q.shape[:-2])
    shape = (*q.shape[:-1], n)
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        s = torch.empty(shape, dtype=torch.float32, device=q.device)
        empty = torch.empty((bh * m,), dtype=torch.uint8, device=q.device)
        math_product._scores[(triton.cdiv(m, 32), triton.cdiv(n, 32), bh)](
            q,
            k,
            s,
            h,
            m,
            n,
            d,
            math_product.stride4(q),
            math_product.stride4(k),
            1.0,
            1.0,
            32,
            max(16, triton.next_power_of_2(d)),
            num_warps=4,
            num_stages=1,
        )
        bias = q if mask is None else mask.expand(shape)
        width = triton.next_power_of_2(n)
        _apply_bias[(bh * m,)](
            s,
            bias,
            empty,
            h,
            m,
            n,
            math_product.stride4(bias),
            mask is not None and mask.dtype == torch.bool,
            mask is not None,
            width,
        )
        stages = min(n, 32).bit_length() - 1
        a, b, event = constants(q.device)
        torch.cuda.current_stream(q.device).wait_event(event)
        _forward[(bh * m, 1)](
            s, s, a, b, n, 1, 1 << stages, stages, width, enable_fp_fusion=False
        )
        _zero_masked[(bh * m,)](s, empty, n, width)
        return contract(s, v, n)


@contextmanager
def install():
    parent = wide.eligible

    def eligible(q, k, v, mask, drop, causal, scale, gqa):
        return (
            not causal
            and scale == 1.0
            and parent(q, k, v, mask, drop, causal, scale, gqa)
            and q.size(-2) < k.size(-2)
            and all(t.stride(-1) == 1 for t in (q, k, v))
            and all(x % 8 == 0 for x in (*q.shape[-2:], *v.shape[-2:]))
        )

    with (
        patch.object(wide, "eligible", eligible),
        patch.object(math_product, "calculate", calculate),
        math_product.install() as hits,
    ):
        yield hits
