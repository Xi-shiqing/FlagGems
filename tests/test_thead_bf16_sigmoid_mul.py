"""Check fused PPU BF16 sigmoid and multiply against separate Gems ops."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name != "thead", reason="PPU BF16 fused activation API"
)


@pytest.mark.sigmoid_mul
@pytest.mark.parametrize("layout", ["flat", "broadcast"])
@pytest.mark.parametrize("requires_grad", [(True, True), (True, False), (False, True)])
def test_thead_bf16_sigmoid_mul(layout, requires_grad):
    generator = torch.Generator().manual_seed(101)
    output_shape = (3, 513)
    gate_shape = output_shape if layout == "flat" else (3, 1)
    value_shape = output_shape if layout == "flat" else (1, 513)

    def sample(shape):
        return torch.randn(shape, generator=generator, device="cpu").to(
            device=flag_gems.device, dtype=torch.bfloat16
        )

    gate = sample(gate_shape).requires_grad_(requires_grad[0])
    value = sample(value_shape).requires_grad_(requires_grad[1])
    upstream = sample(output_shape)
    differentiable_inputs = tuple(x for x in (gate, value) if x.requires_grad)

    with flag_gems.use_gems():
        with torch.no_grad():
            actual = flag_gems.sigmoid_mul(gate, value)
            expected = torch.sigmoid(gate) * value
            assert not actual.requires_grad
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        actual = flag_gems.sigmoid_mul(gate, value)
        expected = torch.sigmoid(gate) * value
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual_gradients = torch.autograd.grad(actual, differentiable_inputs, upstream)
        expected_gradients = torch.autograd.grad(expected, differentiable_inputs, upstream)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients):
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=0, rtol=0)
