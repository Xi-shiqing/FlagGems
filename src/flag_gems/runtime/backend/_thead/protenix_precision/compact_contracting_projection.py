"""Bounded-workspace BF16 projections with an aligned, contracting inner dimension."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from . import interval_mm_dispatch
from .midpoint_mm import eligible as compact_layout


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
        or t.has_names()
        or t.is_neg()
        for t in (a, b, out)
    ):
        return False
    if not compact_layout(a, b, out):
        return False
    m, k = a.shape
    n = b.size(1)
    return (
        n < k
        and n % 16 == 0
        and k % 16 == 0
        and m * n <= 256 * 1024
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install():
    with (
        patch.object(interval_mm_dispatch, "eligible", supported),
        interval_mm_dispatch.install() as hits,
    ):
        yield hits
