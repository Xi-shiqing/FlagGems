"""Use groups of 16 on vector-aligned, large BF16 strided products, including complete K tiles."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton

from . import fulltile_screen13, layout_bmm, striped_odd_product
from .guarded_volume19 import Guarded, _select, check_range


class FullBlocks(Guarded):
    def __getitem__(self, grid):
        fallback = super().__getitem__(grid)

        def kernel(a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw):
            batch = a.size(0)
            if k % 32 or batch * m * n * k < 2**27:
                return fallback(
                    a, b, c, f, m, n, k, sa, sb, page, lanes, group, tile, **kw
                )
            assert (group, page, lanes) == (16, 256, 16) and grid == (
                triton.cdiv(m * n, page),
                batch,
            )
            assert a.is_contiguous() and b.mT.is_contiguous() and c.is_contiguous()
            assert (
                a.shape == (batch, m, k)
                and b.shape == (batch, k, n)
                and c.shape == (batch, m, n)
            )
            assert f.shape == (batch, m, triton.cdiv(n, 32)) and f.dtype == torch.int32
            assert all(t.dtype == torch.bfloat16 for t in (a, b, c))
            bad = torch.zeros(1, device=a.device, dtype=torch.int32)
            for t in (a, b):
                check_range[(triton.cdiv(t.numel(), 4096),)](
                    t, bad, t.numel(), 4096, num_warps=4
                )
            launch = (triton.cdiv(m * triton.cdiv(n, 32), self.words), batch)
            kw["num_warps"] = 1
            for fast in (True, False):
                _select[launch](
                    a,
                    b,
                    c,
                    f,
                    bad,
                    m,
                    n,
                    k,
                    sa,
                    sb,
                    self.words,
                    self.lanes,
                    tile,
                    fast,
                    **kw,
                )

        return kernel


_repair_scaled = FullBlocks()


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
        64 <= k <= 2048
        and min(m, n) >= 32
        and (k % 16 or (batch * m * n * k >= 2**27 and m * n >= 2**20))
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
    group = 16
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
            # K % tile_depth == K. This puts masked lanes only beyond the last term.
            tile_depth = triton.next_power_of_2(k + 1)
            step = max(
                1, (64 * 1024**2) // (2 * k * (m + n) + 4 * m * ((n + 31) // 32))
            )
            with (
                patch.object(layout_bmm, "_repair", _repair_scaled),
                patch.object(layout_bmm, "_screen", fulltile_screen13._screen),
            ):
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
