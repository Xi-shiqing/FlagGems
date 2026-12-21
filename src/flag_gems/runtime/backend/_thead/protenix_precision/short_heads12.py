"""Retain FP32 probabilities for BF16 math attention until the value product finishes."""

import math
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from flag_gems.ops.tf32_precision import tf32_enabled_for_active_module

from .interleaved_attention_order import calculate
from .packed_attention_precision import packed_heads


def eligible(q, k, v, mask, drop, causal, scale, gqa):
    if (
        drop
        or gqa
        or q.dtype != torch.bfloat16
        or k.dtype != q.dtype
        or v.dtype != q.dtype
    ):
        return False
    if not q.is_cuda or q.ndim not in (3, 4) or q.ndim != k.ndim or k.ndim != v.ndim:
        return False
    if (
        q.shape[:-2] != k.shape[:-2]
        or q.shape[:-2] != v.shape[:-2]
        or q.size(-1) != k.size(-1)
        or k.size(-2) != v.size(-2)
    ):
        return False
    device_tensors = (q, k, v) if mask is None else (q, k, v, mask)
    if any(
        t.device != q.device
        or t.layout != torch.strided
        or t.is_nested
        or t.is_neg()
        or t.has_names()
        for t in device_tensors
    ):
        return False
    if torch.is_grad_enabled() and any(t.requires_grad for t in device_tensors):
        return False
    if (
        torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    policy = torch.backends.cuda
    if not policy.math_sdp_enabled() or any(
        f()
        for f in (
            policy.flash_sdp_enabled,
            policy.mem_efficient_sdp_enabled,
            policy.cudnn_sdp_enabled,
        )
    ):
        return False
    score_shape = (*q.shape[:-1], k.size(-2))
    if mask is not None:
        if (
            causal
            or mask.dtype not in (torch.bool, q.dtype, torch.float32)
            or mask.ndim > len(score_shape)
        ):
            return False
        if any(
            m not in (1, n) for m, n in zip(reversed(mask.shape), reversed(score_shape))
        ):
            return False
    if min(q.shape) <= 0 or min(k.shape) <= 0 or min(v.shape) <= 0 or k.size(-2) > 4096:
        return False
    # Bound transient score and probability storage on arbitrary supported inputs.
    if torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed():
        return False
    total = (
        math.prod(score_shape) * 8
        + 8 * sum(t.numel() for t in (q, k, v))
        + 4 * q.numel()
    )
    return total <= 192 * 1024**2 and (scale is None or math.isfinite(scale))


@contextmanager
def install():
    mod = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    prior = mod._extra_output
    hits = Counter()

    def execute(q, k, v, mask, drop, causal, scale, gqa):
        if (
            scale == 1.0
            and not causal
            and eligible(q, k, v, mask, drop, causal, scale, gqa)
            and q.size(-2) == k.size(-2)
            and 32 <= k.size(-2) <= 1024
            and max(q.size(-1), v.size(-1)) <= 32
            and v.size(-1) > 0
            and math.prod(q.shape[:-2]) <= 65535
            and all(packed_heads(t) for t in (q, k, v))
            and all(
                sum((d - 1) * s for d, s in zip(t.shape, t.stride())) < 2**31
                for t in (q, k, v) + (() if mask is None else (mask,))
            )
            and tf32_enabled_for_active_module()
        ):
            hits[(tuple(q.shape), v.size(-1))] += 1
            return calculate(q, k, v, mask, drop, causal, scale)
        return prior(q, k, v, mask, drop, causal, scale, gqa) if prior else None

    with patch.object(mod, "_extra_output", execute):
        yield hits
