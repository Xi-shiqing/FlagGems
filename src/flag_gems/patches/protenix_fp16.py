"""Numerical safeguards shared by Protenix FP16 inference and its Torch reference.

The reference can be loaded by file path without importing or registering
FlagGems. Accelerated callers pass optional kernels for the same operations.
"""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import torch


def _fp16_autocast():
    return (
        not torch.is_grad_enabled()
        and torch.is_autocast_enabled()
        and torch.get_autocast_dtype("cuda") == torch.float16
    )


class _TriangleOps:
    """Override matmul in Protenix's triangle module only."""

    def __init__(self, original, layout, calls):
        self.original = original
        self.layout = layout
        self.calls = calls

    def __getattr__(self, name):
        return getattr(self.original, name)

    def matmul(self, a, b, *args, **kwargs):
        if (
            args
            or kwargs
            or not _fp16_autocast()
            or type(a) is not torch.Tensor
            or type(b) is not torch.Tensor
            or not a.is_cuda
            or a.device != b.device
            or a.ndim != 3
            or b.ndim != 3
            or a.size(0) != b.size(0)
            or a.dtype not in (torch.float16, torch.float32)
            or b.dtype not in (torch.float16, torch.float32)
        ):
            return self.original.matmul(a, b, *args, **kwargs)

        # The product goes directly into LayerNorm. Rounding the long dot
        # product to FP16 before normalization can overflow even on short inputs.
        self.calls["wide_bmm"] += 1
        with torch.autocast("cuda", enabled=False):
            result = torch.bmm(a.half(), b.half(), out_dtype=torch.float32)
        # Small transposes are cheaper on the default layout conversion path.
        if self.layout is not None and result.numel() >= (1 << 21):
            transposed = self.layout(result)
            if transposed is not None:
                self.calls["triangle_layout"] += 1
                return transposed
        return result


def _mean_segments(src, index, dim_size):
    """Group valid one-dimensional indices, preserving order within each group."""
    if (
        type(src) is not torch.Tensor
        or type(index) is not torch.Tensor
        or not src.is_cuda
        or index.device != src.device
        or index.ndim != 1
        or index.numel() == 0
        or index.dtype != torch.int64
        or src.ndim not in (2, 3)
        or src.size(-2) != index.numel()
        or src.dtype not in (torch.float16, torch.float32)
        or src.layout != torch.strided
        or index.layout != torch.strided
        or not src.numel()
        or torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return None
    n = int(index[-1]) + 1 if dim_size is None else dim_size
    if not isinstance(n, int) or n < 1:
        return None
    valid = (index[0] >= 0) & (index[-1] < n) & (index[1:] >= index[:-1]).all()
    if not bool(valid):
        # Interleaved groups are uncommon. A half-precision scatter can
        # overflow even when the final mean is representable. Keep the
        # original order among equal keys, and never hide invalid indices.
        index, order = torch.sort(index, stable=True)
        if dim_size is None:
            n = int(index[-1]) + 1
        if not bool((index[0] >= 0) & (index[-1] < n)):
            return None
        src = src.index_select(-2, order)
    keys = torch.arange(n + 1, dtype=index.dtype, device=index.device)
    return src, torch.searchsorted(index.contiguous(), keys)


@contextmanager
def _fp16_precision(*, layout=None):
    from protenix.model import utils
    from protenix.model.modules import pairformer, primitives
    from protenix.model.triangular import triangular

    if isinstance(triangular.torch, _TriangleOps):
        raise RuntimeError("Protenix FP16 inference contexts cannot overlap")

    calls = dict(wide_bmm=0, single_fp32=0, ordered_mean=0, triangle_layout=0)
    calls["msa_fp32_chunks"] = 0
    msa = pairformer.MSAStack.inference_forward
    transition = primitives.Transition.forward
    scatter = utils.scatter

    @wraps(msa)
    def stable_msa(self, m, z, chunk_size=2048):
        if (
            self.training
            or m.ndim != 3
            or not m.is_cuda
            or not m.numel()
            or m.dtype not in (torch.float16, torch.float32)
            or not _fp16_autocast()
        ):
            return msa(self, m, z, chunk_size)

        def finite(x):
            low, high = torch.aminmax(x)
            return bool(torch.isfinite(low) & torch.isfinite(high))

        # The MSA stack updates its input in place. Keep the original until
        # both residuals have been evaluated, so a failed projection can be
        # recomputed from the same data without consuming another random draw.
        result = msa(self, m.clone(), z, chunk_size)
        if finite(result):
            return result

        with torch.autocast("cuda", enabled=False):
            wide = result.float()
            for start in range(0, m.size(0), chunk_size):
                rows = slice(start, start + chunk_size)
                if finite(result[rows]):
                    continue
                # MSA sequences share z but do not reduce over one another.
                # Preserve the rounding of all successful rows, even when
                # they share a chunk with an overflow. index_select creates
                # independent storage before the in-place FP32 replay.
                valid = torch.isfinite(result[rows]).flatten(1).all(1)
                ids = (~valid).nonzero().flatten()
                values = m[rows].index_select(0, ids).float()
                corrected = msa(self, values, z.float(), chunk_size)
                if not finite(corrected):
                    raise FloatingPointError("Nonfinite MSA update after FP32 replay")
                wide[rows].index_copy_(0, ids, corrected)
                calls["msa_fp32_chunks"] += 1
            return wide

    @wraps(transition)
    def stable_transition(self, x):
        # The unbatched single representation has one row per token. Its
        # gated projection can exceed FP16 range before the residual add.
        # Keep the much larger pair transition under the original autocast.
        if (
            x.ndim == 2
            and not self.training
            and x.is_cuda
            and x.dtype in (torch.float16, torch.float32)
            and _fp16_autocast()
            and self.linear_no_bias.weight.dtype == torch.float32
        ):
            calls["single_fp32"] += 1
            with torch.autocast("cuda", enabled=False):
                return transition(self, x.float())
        return transition(self, x)

    @wraps(scatter)
    def stable_scatter(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        if dim == -2 and reduce == "mean" and out is None:
            segments = _mean_segments(src, index, dim_size)
            if segments is not None:
                src, offsets = segments
                # Atom-to-token indices form runs. Sum each run in input
                # order so that atomic scheduling cannot change the result.
                if src.ndim == 3:
                    # A singleton atom axis may have an arbitrary stride,
                    # even on a contiguous tensor. segment_reduce uses this
                    # stride to find the next batch of features.
                    if src.size(1) == 1 and src.stride(1) != src.size(2):
                        src = src.clone(memory_format=torch.contiguous_format)
                    offsets = offsets.expand(src.size(0), -1).contiguous()
                calls["ordered_mean"] += 1
                return torch.segment_reduce(
                    src.float(), "mean", offsets=offsets, axis=src.ndim - 2, initial=0.0
                ).to(src.dtype)
        return scatter(src, index, dim, out, dim_size, reduce)

    with (
        patch.object(
            triangular, "torch", _TriangleOps(triangular.torch, layout, calls)
        ),
        patch.object(pairformer.MSAStack, "inference_forward", stable_msa),
        patch.object(primitives.Transition, "forward", stable_transition),
        patch.object(utils, "scatter", stable_scatter),
    ):
        yield calls


@contextmanager
def native_protenix_fp16():
    """Run the same range protection and ordered means using native Torch ops.

    Use with Protenix's torch triangle path on a PPU with FP32-output BMM.
    This process-wide context is for one inference runner at a time.
    """
    with _fp16_precision() as calls:
        yield calls
