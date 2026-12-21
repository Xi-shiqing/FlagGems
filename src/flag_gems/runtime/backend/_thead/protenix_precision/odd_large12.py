"""Align BF16 odd leading dimensions on large grids with the measured eight-product order."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import triton

from . import layout_bmm, striped_odd_product
from .layout_bmm import supported as legal_layout
from .scaled_group_bmm import _repair_scaled


def eligible(a, b, out):
    if not legal_layout(a, b, out):
        return False
    batch, m, k = a.shape
    n = b.size(2)
    lda = m if a.stride(1) == 1 else k
    ldb = k if b.stride(1) == 1 else n
    return bool(
        k % 2
        and ((lda | ldb | n) & 1)
        and batch * triton.cdiv(m, 64) * triton.cdiv(n, 64) >= 128
    )


@contextmanager
def install():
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
            group, tile_depth = 8, 32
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
