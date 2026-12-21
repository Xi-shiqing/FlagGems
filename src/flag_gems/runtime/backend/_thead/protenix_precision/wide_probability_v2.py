"""Retain FP32 probabilities for BF16 math attention until the value product finishes."""

import math
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch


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


def calculate(q, k, v, mask, drop, causal, scale):
    ops = import_module("flag_gems.runtime.backend._thead.ops.sdpa_math")
    with torch.autocast("cuda", enabled=False):
        mask = (
            mask.float() if mask is not None and mask.dtype == torch.bfloat16 else mask
        )
        out, _ = ops._ordered_forward(
            q.float(), k.float(), v.float(), mask, drop, causal, scale
        )
        return out.to(q.dtype)


@contextmanager
def install():
    op = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    original = op._extra_output
    hits = Counter()

    def route(q, k, v, mask, drop, causal, scale, gqa):
        if eligible(q, k, v, mask, drop, causal, scale, gqa):
            out = calculate(q, k, v, mask, drop, causal, scale)
            hits[(tuple(q.shape), k.size(-2), v.size(-1), scale)] += 1
            return out
        return original(q, k, v, mask, drop, causal, scale, gqa) if original else None

    with patch.object(op, "_extra_output", route):
        yield hits
