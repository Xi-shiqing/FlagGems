"""Decode eight BF16 mask words together and preserve the original residual-first order."""

import triton

from .batch_rz13 import _select
from .scaled_group_bmm import _repair_scaled


class Select:
    def __getitem__(self, grid):
        def kernel(a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw):
            batch = int(a.size(0))
            if (
                (group, page, lanes) != (16, 256, 16)
                or grid != (triton.cdiv(m * n, page), batch)
                or k % 32 == 0
            ):
                return _repair_scaled[grid](
                    a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw
                )
            words = 4 if batch * m * n < 256 * 1024 else 8
            kw["num_warps"] = 1
            return _select[(triton.cdiv(m * triton.cdiv(n, 32), words), batch)](
                a, b, c, f, m, n, k, sa, sb, words, 16, tile, **kw
            )

        return kernel
