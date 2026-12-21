"""Check BF16 tile residency and reduction length for BF16 gate projections."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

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
