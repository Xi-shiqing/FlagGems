"""Refine BF16 batched products with an interleaved left operand and two-element alignment."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from .layout_bmm import compute, schedule


def supported(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        type(t) is not torch.Tensor
        or t.layout != torch.strided
        or t.ndim != 3
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.has_names()
        or t.is_neg()
        for t in (a, b, out)
    ):
        return False
    batch, m, k = a.shape
    n = b.size(2)
    return (
        1 < batch <= 65535
        and 64 <= k <= 1024
        and k % 4 == 2
        and n % 2 == 0
        and m >= 32
        and n >= 4 * m
        and a.stride() == (1, k * batch, batch)
        and b.is_contiguous()
        and out.is_contiguous()
        and b.shape[:2] == (batch, k)
        and out.shape == (batch, m, n)
        and a.device == b.device == out.device
        and max(t.numel() for t in (a, b, out)) < 2**31
        and schedule(a, b) == (16, 64)
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install():
    mod = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    original = mod.try_interleaved_bf16_bmm
    hits = Counter()

    def dispatch(a, b, out, kernel, **kw):
        if (
            kw.get("bias") is not None
            or kw.get("alpha", 1) != 1
            or kw.get("beta", 0) != 0
            or not supported(a, b, out)
        ):
            return original(a, b, out, kernel, **kw)
        value = compute(a, b, out)
        hits[tuple(a.shape) + (b.size(2),)] += 1
        return value

    with patch.object(mod, "try_interleaved_bf16_bmm", dispatch):
        yield hits
