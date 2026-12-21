"""Render narrow BF16 outputs in a 32-by-16 tile with precise midpoint repair."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from .interval_long_mm import _fix, _multiply


def eligible(a, b, c):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        t.ndim != 2
        or not t.is_cuda
        or t.layout != torch.strided
        or t.dtype != torch.bfloat16
        or t.is_neg()
        or t.has_names()
        for t in (a, b, c)
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    return (
        a.device == b.device == c.device
        and a.is_contiguous()
        and b.T.is_contiguous()
        and c.is_contiguous()
        and 0 < n < 32
        and 16 <= k <= 256
        and k % 16 == 0
        and b.size(0) == k
        and c.shape == (m, n)
        and 0 < m
        and max(m * k, m * n, k * n) < 2**31
        and not any(torch._C._overlaps(c, t) for t in (a, b))
    )


@contextmanager
def install():
    counts = Counter()

    def wrap(old):
        def call(a, b, c, *args, **kw):
            if (
                kw
                or not eligible(a, b, c)
                or (args and args != (a.size(0), b.size(1), a.size(1)))
            ):
                return old(a, b, c, *args, **kw)
            m, k = a.shape
            n = b.size(1)
            span = max(1, (8 * 1024**2) // n)
            for first in range(0, m, span):
                x = a[first : first + span]
                y = c[first : first + span]
                rows = x.size(0)
                flags = torch.empty_like(y, dtype=torch.uint8)
                _multiply[(triton.cdiv(rows, 32), triton.cdiv(n, 16))](
                    x,
                    b,
                    y,
                    flags,
                    rows,
                    n,
                    k,
                    x.stride(),
                    b.stride(),
                    16,
                    32,
                    16,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                _fix[(triton.cdiv(rows * n, 256),)](
                    x,
                    b,
                    y,
                    flags,
                    rows,
                    n,
                    k,
                    x.stride(),
                    b.stride(),
                    256,
                    16,
                    num_warps=4,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
            counts[(m, n, k)] += 1
            return c

        return call

    generic = import_module("flag_gems.ops.mm")
    mods = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_dispatch_ppu_mm")
    }
    with ExitStack() as stack:
        for mod, key in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in mods
        ]:
            stack.enter_context(patch.object(mod, key, wrap(getattr(mod, key))))
        yield counts
