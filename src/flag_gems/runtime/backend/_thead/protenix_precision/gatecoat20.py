"""Dispatch a second BF16 check for shared-input projections.

Keep the installed route for non-shared inputs, all existing corrected
kernels, and inputs whose temporary buffers fail the common footprint test.
"""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from . import guardhead20, two_carry19
from .gatecriteria20 import streamed


@contextmanager
def install():
    mod = import_module("flag_gems.fused.protenix")
    prior = mod._PPU_GATE_EPILOGUE
    hits = Counter()

    def route(x, y, w, g, mask, fp32):
        if (
            x is y
            and x.is_cuda
            and fp32
            and x.ndim >= 2
            and w.ndim == 2
            and x.size(-1) > 0
        ):
            width, depth = w.shape
            rows = x.numel() // x.size(-1)
            if 2 * rows * width > 128 * 1024**2:
                gpu = torch.cuda.get_device_properties(x.device)
                cache = max(
                    int(getattr(gpu, n, 0) or 0)
                    for n in ("l2_cache_size", "L2_cache_size")
                )
                if streamed(rows, width, depth, cache, True):
                    proposal = two_carry19.fused(
                        x, y, w, g, mask, fp32, 4096, binary=True
                    )
                    if proposal is not None:
                        hits[rows, width, depth] += 1
                        return proposal
        return prior(x, y, w, g, mask, fp32)

    with patch.object(mod, "_PPU_GATE_EPILOGUE", route):
        yield hits


def bind(st, keys="CHSGTVDQ", floating=""):
    seen = guardhead20.bind(st, keys.replace("G", ""), floating)
    if "G" in keys:
        seen["gate"] = st.enter_context(install())
    return seen
