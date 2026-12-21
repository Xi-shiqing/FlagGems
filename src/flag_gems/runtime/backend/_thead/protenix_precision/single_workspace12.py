"""PPU BF16 large non-aligned contractions with tail padding after the final 16-term group."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from .interval_long_mm import compute


def eligible(a, b, out):
    if (
        not all(isinstance(t, torch.Tensor) for t in (a, b, out))
        or torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if a.ndim != 2 or b.ndim != 2 or out.ndim != 2:
        return False
    if not all(
        t.is_cuda
        and t.device == a.device
        and t.layout == torch.strided
        and t.dtype == torch.bfloat16
        and not t.is_neg()
        and not t.has_names()
        for t in (a, b, out)
    ):
        return False
    m, k = a.shape
    n = b.size(1)
    tiles = ((m + 127) // 128) * ((n + 127) // 128)
    # A byte per output is needed even when no entry is repaired.
    # Avoid repeatedly packing B when this exceeds the existing flag workspace.
    if m * n > 32 * 1024**2:
        return False
    return (
        tiles >= 264
        and k >= 64
        and k % 16 != 0
        and a.stride(0) == 1
        and b.stride(1) == 1
        and a.stride(1) % 16 == b.stride(0) % 16 == 0
        and min(m, n) >= 32
        and b.size(0) == k
        and out.shape == (m, n)
        and out.is_contiguous()
        and not any(torch._C._overlaps(out, t) for t in (a, b))
        and max(
            sum((d - 1) * s for d, s in zip(t.shape, t.stride())) for t in (a, b, out)
        )
        < 2**31
    )


@contextmanager
def install():
    counts = Counter()

    def product(a, b, c):
        m, k = a.shape
        n = b.size(1)
        compute(a, b, out=c)
        counts[(m, n, k)] += 1
        return c

    def mm(old):
        def apply(a, b, c, *args, **kw):
            if (
                not kw
                and eligible(a, b, c)
                and (not args or args == (a.size(0), b.size(1), a.size(1)))
            ):
                return product(a, b, c)
            return old(a, b, c, *args, **kw)

        return apply

    def bmm(old):
        def apply(a, b, c, *args, **kw):
            if (
                a.ndim == b.ndim == c.ndim == 3
                and a.size(0) == b.size(0) == c.size(0) == 1
                and not kw.get("check_overlap", False)
                and kw.get("bias") is None
                and kw.get("alpha", 1) == 1
                and kw.get("beta", 0) == 0
                and eligible(a[0], b[0], c[0])
            ):
                product(a[0], b[0], c[0])
                return c
            return old(a, b, c, *args, **kw)

        return apply

    generic = import_module("flag_gems.ops.mm")
    interleaved = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    with ExitStack() as scope:
        scope.enter_context(patch.object(generic, "general_mm", mm(generic.general_mm)))
        for name in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            scope.enter_context(
                patch.object(interleaved, name, bmm(getattr(interleaved, name)))
            )
        for mod in set(
            m
            for m in tuple(sys.modules.values())
            if m is not None and "/_thead/ops/" in str(getattr(m, "__file__", ""))
        ):
            for name, adapter in (("_dispatch_ppu_mm", mm), ("_dispatch_ppu_bmm", bmm)):
                if hasattr(mod, name):
                    scope.enter_context(
                        patch.object(mod, name, adapter(getattr(mod, name)))
                    )
        yield counts
