"""Handle contiguous BF16 contracting projections with bounded temporary storage per slab."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from . import interval_mm_dispatch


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
    return (
        m > 0
        and 16 <= n < k <= 1024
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
    with (
        patch.object(interval_mm_dispatch, "eligible", supported),
        interval_mm_dispatch.install() as counts,
    ):
        yield counts
