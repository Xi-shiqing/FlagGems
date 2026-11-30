import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU sigmoid")


def registered_modules():
    return [m for m in tuple(sys.modules.values())
            if str(getattr(m, "__file__", "")).endswith("/_thead/ops/sigmoid.py")]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["dense", "offset", "transpose", "small", "empty"])
def test_sigmoid_forward(dtype, layout):
    n = 257 * 256
    if dtype == torch.bfloat16:
        bits = torch.arange(n + 1, dtype=torch.int32).to(torch.int16)
        x = bits.view(dtype).to(flag_gems.device)
    else:
        x = torch.randn(n + 1, generator=torch.Generator().manual_seed(715)).mul_(30)
        x[:8] = torch.tensor([0., -0., float("inf"), -float("inf"), float("nan"), 2.**-127, -2.**-127, -100.])
        x = x.to(flag_gems.device)
    offset = int(layout == "offset")
    x = x[offset: n + offset].view(257, 256)
    if layout == "transpose":
        x = x.T
    elif layout == "small":
        x = x[:1]
    elif layout == "empty":
        x = x[:0]
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    with flag_gems.use_gems():
        mods = registered_modules()
        assert mods
        with ExitStack() as disabled:
            for mod in mods:
                disabled.enter_context(patch.object(mod, "try_dense_sigmoid", return_value=None))
            expected = torch.sigmoid(x)
        assert (mods[0].try_dense_sigmoid(x) is not None) == (layout in ("dense", "offset"))
        actual = torch.sigmoid(x)
        assert actual.stride() == expected.stride()
        assert torch.equal(actual.contiguous().view(bits), expected.contiguous().view(bits))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sigmoid_derivatives(dtype):
    gen = torch.Generator().manual_seed(8622)
    x, grad, grad_grad = [torch.randn(257, 256, generator=gen).to(dtype).to(flag_gems.device)
                          for _ in range(3)]
    x.requires_grad_()

    def derivatives(func):
        y = func(x)
        dx, = torch.autograd.grad(y, x, grad, create_graph=True)
        ddx, = torch.autograd.grad(dx, x, grad_grad)
        return [y, dx, ddx]

    with flag_gems.use_gems():
        mods = registered_modules()
        assert mods
        with ExitStack() as disabled:
            for mod in mods:
                disabled.enter_context(patch.object(mod, "try_dense_sigmoid", return_value=None))
            refs = derivatives(torch.sigmoid)
        for op in (torch.sigmoid, mods[0].sigmoid):
            for actual, expected in zip(derivatives(op), refs):
                assert torch.equal(actual, expected)
