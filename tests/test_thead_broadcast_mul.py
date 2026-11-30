import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU multiplication")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("kind", ["float", "int", "zero", "batch_left", "batch_right", "strided", "mixed"])
def test_mul_broadcast(dtype, kind):
    gen = torch.Generator().manual_seed(322)
    x = torch.randn(3, 39, 65, generator=gen).to(dtype)
    y = torch.randn(1, 39, 65, generator=gen).to(dtype)
    x.reshape(-1)[:7] = torch.tensor([0., -0., float("nan"), float("inf"), -float("inf"),
                                      2.**-126, 2.**-127], dtype=dtype)
    x.requires_grad_()
    a, b = [t.to(flag_gems.device).detach().requires_grad_() for t in (x, y)]
    if kind == "batch_left":
        a, b = b, a
    elif kind in ("float", "int", "zero"):
        b = {"float": 0.51321, "int": -3, "zero": -0.0}[kind]
    elif kind == "strided":
        a, b = a.transpose(-2, -1), b.transpose(-2, -1)
    elif kind == "mixed":
        b = b.to(torch.float32 if dtype == torch.bfloat16 else torch.bfloat16)
    with flag_gems.use_gems():
        mods = [m for m in tuple(sys.modules.values())
                if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mul.py")]
        assert mods
        with ExitStack() as disabled:
            for m in mods:
                disabled.enter_context(patch.object(m, "try_broadcast_mul", return_value=None))
            ref = torch.mul(a, b)
            inputs = (a, b) if isinstance(b, torch.Tensor) else (a,)
            weights = torch.randn(ref.shape, generator=gen).to(ref.dtype).to(ref.device)
            wanted = torch.autograd.grad(ref, inputs, weights)
        result = torch.mul(a, b)
        grads = torch.autograd.grad(result, inputs, weights)
        assert (mods[0].try_broadcast_mul(a, b) is not None) == (kind not in ("strided", "mixed"))
        assert result.stride() == ref.stride() and result.dtype == ref.dtype
        bits = torch.int32 if result.dtype == torch.float32 else torch.int16
        assert torch.equal(result.contiguous().view(bits), ref.contiguous().view(bits))
        for actual, expected in zip(grads, wanted):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)
