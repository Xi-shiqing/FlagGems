from contextlib import ExitStack
import sys
from unittest.mock import patch

import pytest
import torch

import flag_gems


pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU multiplication")


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["dense", "offset", "transpose", "broadcast", "scalar", "empty", "mixed"])
def test_registered_mul(dtype, layout):
    gen = torch.Generator().manual_seed(673623)
    a, b = [torch.randn(7, 129, generator=gen).to(dtype) for _ in range(2)]
    a[0, :5] = torch.tensor([-0., 0., float("inf"), float("nan"), 2.**-127], dtype=dtype)
    b[0, :5] = torch.tensor([2., -2., 0., 1., 2.], dtype=dtype)
    a, b = a.to(flag_gems.device), b.to(flag_gems.device)
    if layout == "offset":
        a, b = a.flatten()[1:], b.flatten()[1:]
    elif layout == "transpose":
        a, b = a.T, b.T
    elif layout == "broadcast":
        b = b[:1]
    elif layout == "scalar":
        b = 2.0
    elif layout == "empty":
        a, b = a[:0], b[:0]
    elif layout == "mixed":
        b = b.to(torch.bfloat16 if dtype == torch.float32 else torch.float32)
    with flag_gems.use_gems(), ExitStack() as stack:
        mods = [m for m in tuple(sys.modules.values())
                if str(getattr(m, "__file__", "")).endswith("/_thead/ops/mul.py")]
        assert mods
        with ExitStack() as off:
            for m in mods:
                off.enter_context(patch.object(m, "try_dense_mul", return_value=None))
            reference = torch.mul(a, b)
        hits = []
        for m in mods:
            original = m.try_dense_mul
            def counted(*args, fn=original):
                result = fn(*args)
                if result is not None:
                    hits.append(True)
                return result
            stack.enter_context(patch.object(m, "try_dense_mul", counted))
        result = torch.mul(a, b)
        assert bool(hits) == (layout in ("dense", "offset"))
        assert result.dtype == reference.dtype and result.stride() == reference.stride()
        bits = torch.int32 if result.dtype == torch.float32 else torch.int16
        assert torch.equal(result.cpu().contiguous().view(bits), reference.cpu().contiguous().view(bits))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_registered_mul_backward(dtype):
    gen = torch.Generator().manual_seed(432)
    a, b, grad = [torch.randn(3, 85, generator=gen).to(dtype) for _ in range(3)]
    with flag_gems.use_gems():
        x, y, g = [t.to(flag_gems.device) for t in (a, b, grad)]
        x.requires_grad_()
        y.requires_grad_()
        dx, dy = torch.autograd.grad(torch.mul(x, y), (x, y), g)
    assert torch.equal(dx.cpu(), grad * b)
    assert torch.equal(dy.cpu(), grad * a)
