"""Large BF16 reduction with short output grids: merge FP32 partials before the BF16 store."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from .bf_operand_scale_mm import _correct
from .midpoint_mm import _fast


def partition(m, n, k):
    tiles = triton.cdiv(m, 128) * triton.cdiv(n, 128)
    waves = max(1, 264 // tiles)
    return 64 * triton.cdiv(triton.cdiv(k, 64), waves)


def eligible(a, b, c):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        t.ndim != 2
        or t.layout != torch.strided
        or not t.is_cuda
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
        and b.size(0) == k
        and c.shape == (m, n)
        and a.is_contiguous()
        and b.T.is_contiguous()
        and c.is_contiguous()
        and min(m, n) >= 32
        and 1024 <= k <= 4096
        and k % 64 == 0
        and n % 8 != 0
        and m * n <= 512 * 1024
        and partition(m, n, k) < k
        and max(m * k, n * k) < 2**31
        and not any(torch._C._overlaps(c, t) for t in (a, b))
    )


def compute(a, b, c):
    m, k = a.shape
    n = b.size(1)
    flags = torch.empty_like(c, dtype=torch.uint8)
    _fast[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        32,
        64,
        32,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
    span = partition(m, n, k)
    _correct[(triton.cdiv(m * n, 16),)](
        a,
        b,
        c,
        flags,
        m,
        n,
        k,
        a.stride(0),
        b.stride(1),
        span,
        8,
        16,
        num_warps=4,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return c


@contextmanager
def install():
    counts = Counter()

    def adapt(old):
        def run(a, b, c, *args, **kw):
            if (
                kw
                or not eligible(a, b, c)
                or (args and args != (a.size(0), b.size(1), a.size(1)))
            ):
                return old(a, b, c, *args, **kw)
            m, k = a.shape
            n = b.size(1)
            counts[(m, n, k, partition(m, n, k))] += 1
            return compute(a, b, c)

        return run

    generic = import_module("flag_gems.ops.mm")
    mods = {
        m
        for m in tuple(sys.modules.values())
        if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mm.py")
        and hasattr(m, "_dispatch_ppu_mm")
    }
    with ExitStack() as stack:
        for mod, name in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in mods
        ]:
            stack.enter_context(patch.object(mod, name, adapt(getattr(mod, name))))
        yield counts
