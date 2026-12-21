"""Match BF16 dot-product grouping for odd leading dimensions, in bounded batch slices."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

from . import layout_bmm


@contextmanager
def install():
    backend = import_module("flag_gems.runtime.backend._thead.ops.bmm_interleaved")
    hits = Counter()

    def wrap(original):
        def dispatch(a, b, out, kernel, **kwargs):
            if (
                kwargs.get("bias") is not None
                or kwargs.get("beta", 0) != 0
                or kwargs.get("alpha", 1) != 1
            ):
                return original(a, b, out, kernel, **kwargs)
            if not layout_bmm.supported(a, b, out):
                return original(a, b, out, kernel, **kwargs)
            batch, m, k = a.shape
            n = b.size(2)
            group, depth = layout_bmm.schedule(a, b)
            bytes_per_batch = 2 * k * (m + n) + 4 * m * ((n + 31) // 32)
            step = max(1, (64 * 1024**2) // bytes_per_batch)
            for start in range(0, batch, step):
                batch_slice = slice(start, min(start + step, batch))
                compute(a[batch_slice], b[batch_slice], out[batch_slice], group, depth)
            hits[batch, m, k, n, group, depth] += 1
            return out

        return dispatch

    with ExitStack() as stack:
        for name in ("try_dense_transposed_bf16_bmm", "try_interleaved_bf16_bmm"):
            stack.enter_context(
                patch.object(backend, name, wrap(getattr(backend, name)))
            )
        yield hits


def compute(a, b, out, group, depth):
    import torch
    import triton

    batch, m, k = a.shape
    n = b.size(2)
    with torch.cuda.device(a.device):
        flags = torch.empty(
            (batch, m, triton.cdiv(n, 32)), device=a.device, dtype=torch.int32
        )
        layout_bmm._screen[(triton.cdiv(m, 32), triton.cdiv(n, 64), batch)](
            a,
            b,
            out,
            flags,
            m,
            n,
            k,
            a.stride(),
            b.stride(),
            32,
            64,
            32,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
        left = a if a.stride(2) == 1 else a.contiguous()
        right = b if b.stride(1) == 1 else b.mT.contiguous().mT
        layout_bmm._repair[(triton.cdiv(m * n, 256), batch)](
            left,
            right,
            out,
            flags,
            m,
            n,
            k,
            left.stride(),
            right.stride(),
            256,
            16,
            group,
            depth,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
        )
