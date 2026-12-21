"""BF16 transposed outer product. Pad only incomplete groups, retaining the aligned kernel otherwise."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from . import alignvol19, fullrange19, rowpad19


def eligible(a, b, out):
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
    ):
        return False
    if any(
        type(t) is not torch.Tensor
        or t.ndim != 3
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
        64 <= k <= 8192
        and min(m, n) >= 32
        and (batch * m * n * k >= 2**27 and m * n >= 2**20)
        and not (m | n) % 8
        and 0 < batch <= 65535
        and a.stride()[1:] == (1, m)
        and b.stride()[1:] == (n, 1)
        and all(
            t.data_ptr() % 16 == 0 and (batch == 1 or t.stride(0) % 8 == 0)
            for t in (a, b, out)
        )
    ):
        return False
    return (
        m * triton.cdiv(n, 32) * 32 < 2**31 - 2048
        and b.shape[:2] == (batch, k)
        and out.shape == (batch, m, n)
        and out.is_contiguous()
        and batch * ((k + 15) // 16 * 16) * max(m, n) < 2**31
        and a.device == b.device == out.device
        and all(
            0 < t.numel() < 2**31
            and sum((d - 1) * s for d, s in zip(t.shape, t.stride())) < 2**31
            for t in (a, b, out)
        )
        and not any(torch._C._overlaps(out, t) for t in (a, b))
    )


@contextmanager
def install():
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")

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
            step = max(
                1,
                (64 * 1024**2)
                // (2 * ((k + 15) // 16 * 16) * (m + n) + 4 * m * ((n + 31) // 32)),
            )
            for begin in range(0, batch, step):
                s = slice(begin, min(batch, begin + step))
                compute = alignvol19.compute if k % 16 == 0 else rowpad19.compute
                compute(a[s], b[s], out[s], (64, 64, 32, 4, 64, 32, 1))
            hits[(batch, m, k, n, 16)] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        hits = stack.enter_context(fullrange19.install())
        for key in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(patch.object(backend, key, wrap(getattr(backend, key))))
        yield hits
