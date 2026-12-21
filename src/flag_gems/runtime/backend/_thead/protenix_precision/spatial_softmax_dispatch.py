"""Dispatch contiguous, non-final softmax reductions at the PPU kernel boundary."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from .spatial_ordered_forward import compute


class SpatialKernel:
    def __init__(self, original, calls):
        self.original = original
        self.calls = calls

    def __getitem__(self, grid):
        def execute(out, x, m, n, k, *args, **kwargs):
            if (
                not args
                and not kwargs
                and 64 <= n <= 2048
                and 1 < k <= 64
                and 0 < m * n * k < 2**31
                and x.numel() == out.numel() == m * n * k
                and x.is_cuda
                and x.device == out.device
                and x.is_contiguous()
                and out.is_contiguous()
                and x.dtype in (torch.bfloat16, torch.float32)
                and out.dtype == torch.float32
                and not torch.is_grad_enabled()
                and not torch._C._overlaps(x, out)
            ):
                compute(x.view(m, n, k), out.view(m, n, k))
                self.calls[(m, n, k)] += 1
                return
            return self.original[grid](out, x, m, n, k, *args, **kwargs)

        return execute


@contextmanager
def install():
    counts = Counter()
    with ExitStack() as stack:
        for path in (
            "flag_gems.ops.softmax",
            "flag_gems.runtime.backend._thead.ops.softmax_fp32",
        ):
            module = import_module(path)
            original = module.softmax_kernel_non_inner
            stack.enter_context(
                patch.object(
                    module, "softmax_kernel_non_inner", SpatialKernel(original, counts)
                )
            )
        yield counts
