"""Expanding BF16 projections. Recompute ambiguous rounding cells with aligned integer products."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from .prefix_projection13 import _project as _weighted
from .projection_rz13 import _repair_bits as _repair
from .residual_projection13 import _project
from .vetted_group13 import check_range
from .vetted_proj13 import _repair_bits as _guarded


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
        and k % 16 == 0
        and 16 <= k <= 256
        and n > k
        and n % 32 == 0
        and b.size(0) == k
        and c.shape == (m, n)
        and m > 0
        and max(m * n, m * k, n * k) < 2**31
        and a.is_contiguous()
        and b.T.is_contiguous()
        and c.is_contiguous()
        and not any(torch._C._overlaps(c, t) for t in (a, b))
    )


@contextmanager
def install():
    hits = Counter()

    def adapt(old):
        def call(a, b, c, *args, **kw):
            if (
                kw
                or not eligible(a, b, c)
                or (args and args != (a.size(0), b.size(1), a.size(1)))
            ):
                return old(a, b, c, *args, **kw)
            m, k = a.shape
            n = b.size(1)
            # Each flag word represents 32 output channels. Bound workspace for tall matrices.
            slab = max(1, (8 * 1024**2) // (n // 8))
            for start in range(0, m, slab):
                rows = min(slab, m - start)
                x = a[start : start + rows]
                y = c[start : start + rows]
                flags = torch.empty((rows, n // 32), dtype=torch.int32, device=a.device)
                large = rows * n * k >= 128 * 1024**2
                screen = _weighted if large else _project
                screen[(triton.cdiv(rows, 32), triton.cdiv(n, 64))](
                    x,
                    b,
                    y,
                    flags,
                    rows,
                    n,
                    k,
                    32,
                    64,
                    32,
                    num_warps=4,
                    num_stages=2,
                    enable_fp_fusion=False,
                )
                if not large:
                    _repair[(triton.cdiv(rows * n, 256),)](
                        x,
                        b,
                        y,
                        flags,
                        rows,
                        n,
                        k,
                        256,
                        16,
                        num_warps=1,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
                else:
                    bad = torch.zeros(1, dtype=torch.int32, device=a.device)
                    for buf in (x, b):
                        check_range[(triton.cdiv(buf.numel(), 4096),)](
                            buf, bad, buf.numel(), 4096, num_warps=4
                        )
                    _guarded[(triton.cdiv(rows * n, 4096),)](
                        x,
                        b,
                        y,
                        flags,
                        bad,
                        rows,
                        n,
                        k,
                        4096,
                        16,
                        num_warps=1,
                        num_stages=1,
                        enable_fp_fusion=False,
                    )
            hits[(m, n, k)] += 1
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
        for mod, name in [(generic, "general_mm")] + [
            (m, "_dispatch_ppu_mm") for m in mods
        ]:
            stack.enter_context(patch.object(mod, name, adapt(getattr(mod, name))))
        yield hits
