"""Apply the same BF16 contraction grouping to contiguous, aligned feature projections."""

from contextlib import contextmanager
from unittest.mock import patch

import torch

from . import grouped_feature_bias


def eligible(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if not all(
        isinstance(t, torch.Tensor)
        and t.ndim == 2
        and t.is_cuda
        and t.dtype == torch.bfloat16
        and t.layout == torch.strided
        and not t.is_neg()
        and not t.has_names()
        for t in (a, b, out)
    ):
        return False
    m, k = a.shape
    n = b.shape[1]
    return (
        a.device == b.device == out.device
        and a.is_contiguous()
        and b.T.is_contiguous()
        and out.is_contiguous()
        and out.shape == (m, n)
        and b.shape[0] == k
        and m > 0
        and n >= 16
        and k >= 16
        and k % 16 == 0
        and max(m * k, m * n, n * k) < 2**31
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install():
    with (
        patch.object(grouped_feature_bias, "eligible", eligible),
        grouped_feature_bias.install() as hits,
    ):
        yield hits
