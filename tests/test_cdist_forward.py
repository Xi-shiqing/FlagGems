import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Shapes for cdist test: (P, M), (R, M) -> (P, R)
# Note: torch.cdist doesn't support float16 on CUDA
CDIST_FORWARD_SHAPES = [
    ((4, 8), (6, 8)),
    ((8, 16), (8, 16)),
    ((16, 32), (16, 32)),
    ((32, 64), (32, 64)),
    ((1, 8), (1, 8)),
    ((2, 3, 8), (2, 4, 8)),  # batch dimension
    ((5, 3, 4), (3, 5, 2, 4)),  # unequal batch dims broadcast (5,) vs (3,5) -> (3,5)
]


@pytest.mark.cdist_forward
@pytest.mark.parametrize("shapes", CDIST_FORWARD_SHAPES)
# torch.cdist doesn't support float16 on CUDA; only float32 is numerically stable
@pytest.mark.parametrize("dtype", [torch.float32])
def test_cdist_forward(shapes, dtype):
    shape1, shape2 = shapes
    x1 = torch.randn(*shape1, dtype=dtype, device=flag_gems.device)
    x2 = torch.randn(*shape2, dtype=dtype, device=flag_gems.device)

    ref_x1 = utils.to_reference(x1)
    ref_x2 = utils.to_reference(x2)

    ref_out = torch.cdist(ref_x1, ref_x2, p=2.0)
    res_out = flag_gems._cdist_forward(x1, x2, p=2.0)

    # cdist L2 computation accumulates error over feature dimension (M up to 128);
    # atol=0.01 is sufficient for float32 comparison
    utils.gems_assert_close(res_out, ref_out, dtype, atol=0.01)


@pytest.mark.cdist_forward
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THEAD BF16 cdist")
@pytest.mark.parametrize(
    "p, mode", [(0.0, None), (1.0, None), (1.5, None), (2.0, 2), (float("inf"), None)]
)
def test_cdist_forward_bf16_autograd(p, mode):
    x1 = (
        torch.tensor(
            [[[2.0, 4.0], [0.25, 1.0]]],
            device=flag_gems.device,
            dtype=torch.bfloat16,
        )
        .transpose(-1, -2)
        .requires_grad_()
    )
    x2 = torch.tensor(
        [[[0.00390625, 0.0]], [[-0.00390625, 0.5]], [[-1.0, 0.0]]],
        device=flag_gems.device,
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    ref_x1 = x1.detach().cpu().float().requires_grad_()
    ref_x2 = x2.detach().cpu().float().requires_grad_()
    expected = torch.ops.aten._cdist_forward(ref_x1, ref_x2, p, mode)
    expected_grads = torch.autograd.grad(expected.sum(), (ref_x1, ref_x2))

    with flag_gems.use_gems(include=["_cdist_forward", "_cdist_backward"]):
        actual = torch.ops.aten._cdist_forward(x1, x2, p, mode)
        actual_grads = torch.autograd.grad(actual.sum(), (x1, x2))

    torch.testing.assert_close(actual.cpu(), expected.to(torch.bfloat16))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(
            actual_grad.cpu(), expected_grad.to(torch.bfloat16), atol=0.02, rtol=0.02
        )
