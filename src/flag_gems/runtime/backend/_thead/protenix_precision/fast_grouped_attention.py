"""Math attention with FP32 weights and an uninterrupted stream of TF32 product groups."""

import math
from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton

from . import normalized_value_product as math_product
from . import wide_probability_v2 as wide
from .fast_grouped_scores import _scores
from .fast_grouped_value import contract
from .ordered_rectangular_attention import _apply_bias, _zero_masked
from .spatial_gradual_exponent import constants
from .spatial_vector_forward import _forward


def calculate(q, k, v, mask, drop, causal, scale):
    m, d = q.shape[-2:]
    n = k.size(-2)
    h = q.size(-3)
    bh = math.prod(q.shape[:-2])
    shape = (*q.shape[:-1], n)
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        s = torch.empty(shape, dtype=torch.float32, device=q.device)
        empty = torch.empty((bh * m,), dtype=torch.uint8, device=q.device)
        _scores[(triton.cdiv(m * n, 32), bh)](
            q,
            k,
            s,
            h,
            m,
            n,
            d,
            math_product.stride4(q),
            math_product.stride4(k),
            32,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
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
