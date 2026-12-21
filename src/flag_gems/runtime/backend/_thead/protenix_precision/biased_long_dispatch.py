"""PPU physical BF16 GEMM epilogue for a broadcast feature bias and long contractions."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from .interval_biased_kernel import compute
from .long_grid_dispatch import eligible


@contextmanager
def install():
    counts = Counter()

    def attempt(a, b, bias, out, name):
        if not (
            isinstance(bias, torch.Tensor)
            and bias.dtype == torch.bfloat16
            and bias.device == a.device
            and bias.layout == torch.strided
            and not bias.is_neg()
            and bias.ndim in (1, 2)
            and b.ndim == 2
            and bias.shape[-1] == b.shape[1]
            and bias.stride(-1) == 1
        ):
            return False
        if bias.ndim == 2:
            if bias.shape[0] != 1 and bias.stride(0) != 0:
                return False
            bias = bias[0]
        if not eligible(a, b, out) or torch._C._overlaps(out, bias):
            return False
        m, k = a.shape
        n = b.shape[1]
        rows = max(1, (32 * 1024**2) // n)
        for start in range(0, m, rows):
            compute(a[start : start + rows], b, bias, out[start : start + rows])
        counts[f"{name}:{m}x{n}x{k}"] += 1
        return True

    class Physical:
        def __init__(self, kernel, name):
            self.original = kernel
            self.name = name

        def __getitem__(self, grid):
            def execute(*args, **kw):
                if self.name == "linear_kernel" and kw.get("BIAS", False):
                    a, w, bias, c = args[:4]
                    if (
                        w.ndim == 2
                        and a.dtype == torch.bfloat16
                        and attempt(a, w.T, bias, c, self.name)
                    ):
                        return
                if (
                    self.name == "addmm_kernel"
                    and len(args) >= 9
                    and args[4:6] == (1, 1)
                ):
                    a, b, bias, c = args[:4]
                    if attempt(a, b, bias, c, self.name):
                        return
                return self.original[grid](*args, **kw)

            return execute

    def gemm(old):
        def execute(a, b, c, *args, **kw):
            bias = kw.get("bias")
            if (
                not args
                and kw.get("alpha", 1) == 1
                and kw.get("beta", 1) == 1
                and attempt(a, b, bias, c, "gemm")
            ):
                return c
            return old(a, b, c, *args, **kw)

        return execute

    with ExitStack() as stack:
        for mod in tuple(sys.modules.values()):
            path = str(getattr(mod, "__file__", ""))
            if "/flag_gems/" not in path or "/ops/" not in path:
                continue
            for name in ("addmm_kernel", "linear_kernel", "_dispatch_ppu_gemm"):
                old = getattr(mod, name, None)
                if old is not None:
                    wrapper = (
                        gemm(old)
                        if name == "_dispatch_ppu_gemm"
                        else Physical(old, name)
                    )
                    stack.enter_context(patch.object(mod, name, wrapper))
        yield counts
