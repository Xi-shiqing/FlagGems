"""Dispatch inference-only centered row normalization for vector-aligned BF16 data."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import torch

from .triangle_row_norm3 import compute


@contextmanager
def install():
    from flag_gems.fused import protenix as backend

    original = backend._PPU_BF16_NORM
    hits = Counter()

    def call(x, w, b, eps):
        shape = x.shape
        ok = (
            not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level < 0
            and not torch._C._are_functorch_transforms_active()
            and type(x) is torch.Tensor
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim in (3, 4)
            and not x.has_names()
            and not x.is_neg()
            and 0 < x.numel() < 2**31
        )
        if ok:
            m, n, d = shape[-3:]
            ok = (
                16 <= d <= 512
                and d & (d - 1) == 0
                and (
                    x.is_contiguous()
                    or (
                        x.stride()[-3:] == (n, 1, m * n)
                        and (x.ndim == 3 or shape[0] == 1 or x.stride(0) == m * n * d)
                    )
                )
                and all(
                    type(v) in (torch.Tensor, torch.nn.Parameter)
                    and v.device == x.device
                    and v.shape == (d,)
                    and v.dtype in (torch.bfloat16, torch.float32)
                    and v.is_contiguous()
                    and not v.is_neg()
                    and not v.has_names()
                    for v in (w, b)
                )
            )
        if not ok:
            return original(x, w, b, eps) if original is not None else None
        hits[(d, x.is_contiguous())] += 1
        return compute(x, w, b, eps)

    with patch.object(backend, "_PPU_BF16_NORM", call):
        yield hits
