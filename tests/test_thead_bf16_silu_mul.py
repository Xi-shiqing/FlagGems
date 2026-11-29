"""Check PPU BF16 SiLU gating against the separate Gems operations."""

import pytest
import torch
import torch.nn.functional as F

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "thead", reason="PPU BF16 fused activation API"
)


@pytest.mark.silu_mul
@pytest.mark.parametrize("layout", ["flat", "strided_broadcast"])
@pytest.mark.parametrize("requires_grad", [(True, True), (True, False), (False, True)])
def test_thead_bf16_silu_mul(layout, requires_grad):
    generator = torch.Generator().manual_seed(102)

    def sample(shape):
        return torch.randn(shape, generator=generator, device="cpu").to(
            device=flag_gems.device, dtype=torch.bfloat16
        )

    shape = (3, 513)
    if layout == "flat":
        gate, value = sample(shape), sample(shape)
    else:
        gate, value = sample((6, 1))[::2], sample((1, 1027))[:, 1::2]
    inputs = (gate.requires_grad_(requires_grad[0]), value.requires_grad_(requires_grad[1]))
    differentiable_inputs = tuple(x for x in inputs if x.requires_grad)
    upstream = sample(shape)

    with flag_gems.use_gems():
        with torch.no_grad():
            actual = flag_gems.silu_mul(*inputs)
            expected = F.silu(gate) * value
            assert not actual.requires_grad
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        actual = flag_gems.silu_mul(*inputs)
        expected = F.silu(gate) * value
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual_gradients = torch.autograd.grad(actual, differentiable_inputs, upstream)
        expected_gradients = torch.autograd.grad(expected, differentiable_inputs, upstream)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)
