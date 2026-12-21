"""Check BF16 tile residency and reduction length for BF16 gate projections."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from .hybrid_gate13 import fused as narrow
from .wide_page13 import fused as packed


@contextmanager
def install():
    mod = import_module("flag_gems.fused.protenix")
    prior = mod._PPU_GATE_EPILOGUE
    hits = Counter()

    def route(x, y, w, g, mask, fp32):
        total = (
            x.numel() // max(x.shape[-1], 1) * w.size(0)
            if x.ndim and w.ndim == 2
            else 0
        )
        # Reuse the generic threshold for amortizing the extra workspace
        # and range check. A bit describes each output, independent of shape.
        # Reserve half of L2 for flags to avoid rereading a mask
        # larger than this working budget. Keep the previous shared route.
        if x is y and total * 2 > 128 * 1024**2:
            return prior(x, y, w, g, mask, fp32)
        if x is not y and x.is_cuda and total > 0 and w.size(0) % 32 == 0:
            gpu = torch.cuda.get_device_properties(x.device)
            size = max(
                int(getattr(gpu, k, 0) or 0) for k in ("l2_cache_size", "L2_cache_size")
            )
            mask_bytes = (total + 7) // 8
            destination = 2 * total
            tiles = (w.size(1) + 31) // 32
            # Preserve the two previously measured streaming decisions.
            short_stream = tiles <= 2 and destination > size
            # Additional policy for a non-resident output. Control the
            # number of uncorrected output-by-K-block rounding opportunities.
            # This is an empirical exposure score in units of flag bytes,
            # not a bound on error or a measurement of physical traffic.
            exposure = 2 * mask_bytes * tiles
            # The wide correction kernel consumes 32 terms per dot tile.
            # Estimate the size of one complete K slice of both BF16
            # operands and both weights, plus one physical bitmap. This
            # is a logical data volume, not an observed cache hit rate.
            rows = total // w.size(0)
            slab = 2 * 2 * min(w.size(1), 32) * (rows + w.size(0))
            fits = slab + mask_bytes <= size
            limited = destination > size and exposure <= size and fits
            if size > 0 and (mask_bytes * 2 > size or short_stream or limited):
                hits[
                    (
                        "streaming",
                        w.size(1),
                        w.size(0),
                        mask_bytes,
                        size,
                        destination,
                        tiles,
                        short_stream,
                        limited,
                        slab,
                    )
                ] += 1
                return prior(x, y, w, g, mask, fp32)
        wide = total > 0 and w.size(0) % 32 == 0 and total * w.size(1) >= 128 * 1024**2
        candidate = (
            packed(x, y, w, g, mask, fp32, 4096)
            if wide
            else narrow(x, y, w, g, mask, fp32)
        )
        if candidate is None:
            return prior(x, y, w, g, mask, fp32)
        hits[(w.size(1), w.size(0), x is y, wide)] += 1
        return candidate

    with patch.object(mod, "_PPU_GATE_EPILOGUE", route):
        yield hits
