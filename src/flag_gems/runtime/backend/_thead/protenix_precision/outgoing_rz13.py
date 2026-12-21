"""Native BF16 group order for a two-element aligned outgoing batched contraction."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from . import layout_bmm, striped_odd_product
from .warp_mask13 import Select

_repair_scaled = Select()


def eligible(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        t.ndim != 3
        or t.layout != torch.strided
        or not t.is_cuda
        or t.dtype != torch.bfloat16
        or t.has_names()
        or t.is_neg()
        for t in (a, b, out)
    ):
        return False
    batch, m, k = a.shape
    n = b.size(2)
    if not (
        64 <= k <= 1024
        and min(m, n) >= 32
        and (m | k | n) % 4 == 2
        and 0 < batch <= 65535
        and a.stride(1) > a.stride(2)
        and b.stride(1) < b.stride(2)
    ):
        return False
    return (
        b.shape[:2] == (batch, k)
        and out.shape == (batch, m, n)
        and out.is_contiguous()
        and a.device == b.device == out.device
        and all(
            0 < t.numel() < 2**31
            and sum((d - 1) * s for d, s in zip(t.shape, t.stride())) < 2**31
            for t in (a, b, out)
        )
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install(group=16, depth=None):
    assert group in (8, 16) and depth in (None, 32, 64, 128)
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    hits = Counter()

    def wrap(original):
        def dispatch(a, b, out, kernel, **kw):
            if (
                kw.get("bias") is not None
                or kw.get("alpha", 1) != 1
                or kw.get("beta", 0) != 0
                or not eligible(a, b, out)
            ):
                return original(a, b, out, kernel, **kw)
            batch, m, k = a.shape
            n = b.size(2)
            # Follow wave_residue_bmm's schedule before slicing the batch for workspace.
            tiles = batch * triton.cdiv(m, 128) * triton.cdiv(n, 128)
            capacity = 264
            tile_depth = depth or (
                32 if max(m, n) <= 128 and (-tiles) % capacity <= capacity // 16 else 64
            )
            step = max(
                1, (64 * 1024**2) // (2 * k * (m + n) + 4 * m * ((n + 31) // 32))
            )
            with patch.object(layout_bmm, "_repair", _repair_scaled):
                for start in range(0, batch, step):
                    s = slice(start, min(batch, start + step))
                    striped_odd_product.compute(
                        a[s].contiguous(),
                        b[s].mT.contiguous().mT,
                        out[s],
                        group,
                        tile_depth,
                    )
            hits[(batch, m, k, n, tile_depth)] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        for n in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(patch.object(backend, n, wrap(getattr(backend, n))))
        yield hits
