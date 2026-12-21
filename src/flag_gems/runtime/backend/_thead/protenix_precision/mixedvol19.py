"""BF16 transposed outer product. Pad only incomplete groups, retaining the aligned kernel otherwise."""

from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

from . import alignvol19, fullrange19, rowpad19
from .paddingvol19 import eligible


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
