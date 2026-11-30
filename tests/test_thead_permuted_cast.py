import sys
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "thead", reason="T-Head dtype conversion"
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "layout", ["transpose", "channels_last", "offset", "holes", "expanded", "reorder"]
)
def test_physical_order_conversion(dtype, layout):
    generator = torch.Generator().manual_seed(731)
    data = torch.randn(3 * 96 * 64 + 11, generator=generator).to(dtype)
    data[12:23] = torch.tensor(
        [
            0.0,
            -0.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            1.00390625,
            1.01171875,
            2.0**-126,
            2.0**-133,
            -1.0,
            2.0,
        ],
        dtype=dtype,
    )
    data = data.to(flag_gems.device)
    skip = 11 if layout == "offset" else 0
    view = data.narrow(0, skip, 3 * 96 * 64).reshape(3, 96, 64).transpose(0, 1)
    memory_format = torch.preserve_format
    if layout == "channels_last":
        view = view.permute(1, 0, 2).reshape(3, 16, 32, 12).permute(0, 3, 1, 2)
    elif layout == "holes":
        view = view[..., ::2]
    elif layout == "expanded":
        view = view[:1].expand(96, -1, -1)
    elif layout == "reorder":
        memory_format = torch.contiguous_format
    view = view.detach().requires_grad_()
    target = torch.bfloat16 if dtype == torch.float32 else torch.float32
    with flag_gems.use_gems():
        modules = [
            m
            for m in tuple(sys.modules.values())
            if str(getattr(m, "__file__", "")).endswith("/_thead/ops/to.py")
            and hasattr(m, "can_cast_storage_order")
        ]
        assert modules

        def convert():
            return torch.ops.aten._to_copy.default(
                view, dtype=target, memory_format=memory_format
            )

        with ExitStack() as off:
            for module in modules:
                off.enter_context(
                    patch.object(module, "can_cast_storage_order", return_value=False)
                )
            reference = convert()
        hits = []

        def observe(fn):
            def wrapped(src, dst):
                accepted = fn(src, dst)
                hits.append(accepted)
                return accepted

            return wrapped

        with ExitStack() as on:
            for module in modules:
                on.enter_context(
                    patch.object(
                        module,
                        "can_cast_storage_order",
                        observe(module.can_cast_storage_order),
                    )
                )
            actual = convert()
        assert hits == [layout in ("transpose", "channels_last", "offset")]
        assert actual.stride() == reference.stride() and actual.dtype == target
        bits = torch.int16 if target == torch.bfloat16 else torch.int32
        y, r = actual.detach().cpu().contiguous(), reference.detach().cpu().contiguous()
        assert torch.equal(y.isnan(), r.isnan())
        assert torch.equal(y.view(bits)[~r.isnan()], r.view(bits)[~r.isnan()])
        weights = torch.randn(actual.shape, generator=generator).to(actual)
        (grad,) = torch.autograd.grad(actual, view, weights)
        torch.testing.assert_close(grad.cpu(), weights.cpu().to(dtype), rtol=0, atol=0)
