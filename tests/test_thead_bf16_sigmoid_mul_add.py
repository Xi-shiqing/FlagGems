"""Regression coverage for BF16 rounding at both fused operation boundaries."""

import pytest
import torch

import flag_gems


@pytest.mark.sigmoid_mul_add
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="PPU fused gating")
@pytest.mark.parametrize("layout", ["flat", "broadcast"])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_bf16_sigmoid_mul_add(layout, requires_grad):
    def tensor(rows):
        return torch.tensor(rows, device="cpu", dtype=torch.bfloat16).to(
            flag_gems.device
        )

    gate = tensor([[1, float("inf"), float("-inf"), float("nan")]])
    value = tensor([[1.0078125, -1, float("inf"), 2]])
    shift = tensor([[-0.734375, 1, 3, 0]])
    if layout == "broadcast":
        gate = gate.T
        value = value.T
        shift = shift.T.expand(2, 4, 1)
    inputs = (gate, value, shift)
    reference = tuple(x.detach().requires_grad_(requires_grad) for x in inputs)
    fused = tuple(x.detach().requires_grad_(requires_grad) for x in inputs)

    with flag_gems.use_gems():
        expected = torch.sigmoid(reference[0]) * reference[1] + reference[2]
        actual = flag_gems.sigmoid_mul_add(*fused)
        torch.testing.assert_close(
            actual.cpu(), expected.cpu(), rtol=0, atol=0, equal_nan=True
        )
        # Exact cancellation requires both sigmoid and product to round to BF16.
        assert actual.reshape(-1)[0].item() == 0

        if requires_grad:
            grad_output = torch.ones_like(actual)
            actual_gradients = torch.autograd.grad(actual, fused, grad_output)
            expected_gradients = torch.autograd.grad(expected, reference, grad_output)
            for actual_grad, expected_grad in zip(actual_gradients, expected_gradients):
                torch.testing.assert_close(
                    actual_grad.cpu(), expected_grad.cpu(), rtol=0, atol=0, equal_nan=True
                )
