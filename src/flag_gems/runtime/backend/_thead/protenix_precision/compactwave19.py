"""Extend sixteen-term BF16 contraction when a 48-by-64 output grid fits one wave."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from .packed_long13 import compute


def supported(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if not all(
        type(t) is torch.Tensor
        and t.ndim == 2
        and t.layout == torch.strided
        and t.is_cuda
        and t.dtype == torch.bfloat16
        and not t.is_neg()
        and not t.has_names()
        for t in (a, b, out)
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    groups = ((m + 47) // 48) * ((n + 63) // 64)
    prev = ((m + 23) // 24) * ((n + 63) // 64) <= 132 and m * n <= 256 * 1024
    return (
        not prev
        and groups <= 132
        and n % 64 == k % 64 == 0
        and m * n <= 512 * 1024
        and m > 0
        and 16 <= n < k
        and 1024 < k <= 4096
        and k % 16 == 0
        and n % 16 == 0
        and b.size(0) == k
        and a.device == b.device == out.device
        and a.is_contiguous()
        and b.T.is_contiguous()
        and out.shape == (m, n)
        and out.is_contiguous()
        and max(m * k, m * n, k * n) < 2**31
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install():
    counts = Counter()

    def adapt(old):
        def multiply(a, b, out, *args, **kwargs):
            if (
                kwargs
                or not supported(a, b, out)
                or (args and args != (a.size(0), b.size(1), a.size(1)))
            ):
                return old(a, b, out, *args, **kwargs)
            compute(a, b, out)
            counts[(a.size(0), b.size(1), a.size(1))] += 1
            return out

        return multiply

    generic = import_module("flag_gems.ops.mm")
    devices = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_dispatch_ppu_mm")
    }
    with ExitStack() as stack:
        for mod, name in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in devices
        ]:
            stack.enter_context(patch.object(mod, name, adapt(getattr(mod, name))))
        yield counts
