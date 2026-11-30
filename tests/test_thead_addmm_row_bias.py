import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems
from flag_gems.runtime import device


pytestmark = pytest.mark.skipif(device.vendor_name != "thead", reason="PPU split-K bias")


@pytest.mark.parametrize("use_tf32", [False, True])
@pytest.mark.parametrize("mode,alpha,beta", [("vector", 1, 1), ("vector", -0.5, 2),
                                            ("vector", 1, 0), ("matrix", 1, 1)])
def test_registered_split_row_bias(mode, alpha, beta, use_tf32):
    rng = torch.Generator().manual_seed(935)
    m, k, n = 257, 128, 128
    a = torch.randn(m, k, generator=rng).to(flag_gems.device)
    b = torch.randn(n, k, generator=rng).to(flag_gems.device).T
    bias = torch.randn(n, generator=rng).to(flag_gems.device)
    if mode == "matrix":
        bias = bias.expand(m, n).clone()
    out = torch.empty(m, n, device=a.device)
    prev = torch.backends.cuda.matmul.allow_tf32
    hits, values = [], []
    try:
        torch.backends.cuda.matmul.allow_tf32 = use_tf32
        with flag_gems.use_gems():
            mods = [mod for mod in tuple(sys.modules.values())
                    if str(getattr(mod, "__file__", "")).endswith("/_thead/ops/addmm_fp32.py")
                    and hasattr(mod, "reduce_row_bias")]
            assert mods
            for enabled in (False, True):
                with ExitStack() as stack:
                    for mod in mods:
                        original = mod.reduce_row_bias

                        def run(*args, fn=original):
                            hits.append(True)
                            return fn(*args)

                        stack.enter_context(patch.object(mod, "reduce_row_bias", run))
                        if not enabled:
                            stack.enter_context(patch.object(mod, "can_read_bias_row", return_value=False))
                    actual = torch.addmm(bias, a, b, alpha=alpha, beta=beta, out=out)
                    assert actual.data_ptr() == out.data_ptr()
                    values.append(out.cpu())
        assert bool(hits) == (mode == "vector")
        assert torch.equal(values[0].view(torch.int32), values[1].view(torch.int32))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
