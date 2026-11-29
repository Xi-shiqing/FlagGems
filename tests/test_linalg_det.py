import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .conftest import QUICK_MODE

DET_SHAPES = (
    [(2, 2), (16, 16), (128, 128)]
    if QUICK_MODE
    else [
        (1, 1),
        (2, 2),
        (3, 3),
        (5, 5),
        (8, 8),
        (16, 16),
        (32, 32),
        (64, 64),
        (128, 128),
        (256, 256),
    ]
)
DET_BATCH_SHAPES = (
    [(2, 3, 16, 16)]
    if QUICK_MODE
    else [
        (2, 4, 4),
        (3, 8, 8),
        (2, 3, 16, 16),
        (4, 2, 32, 32),
        (3, 64, 64),
        (4096, 4, 4),
        (1024, 8, 8),
        (1024, 16, 16),
        (128, 16, 16),
        (4, 32, 32),
        (512, 32, 32),
        (256, 64, 64),
        (32, 128, 128),
        (8, 256, 256),
    ]
)
DET_DTYPES = [torch.float32] + ([torch.float64] if utils.fp64_is_supported else [])


def _scaled_randn(shape, dtype):
    n = shape[-1]
    return torch.randn(shape, dtype=dtype, device=flag_gems.device) / math.sqrt(n)


def _small_ops_det(A):
    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    B = math.prod(batch_shape) if batch_shape else 1
    LU = A.clone().reshape(B, n, n)
    sign = torch.ones(B, dtype=A.dtype, device=A.device)
    bidx = torch.arange(B, device=A.device)
    for k in range(n):
        p = LU[:, k:, k].abs().argmax(dim=-1) + k
        swap = p != k
        sign = torch.where(swap, -sign, sign)
        row_k = LU[:, k, :].clone()
        row_p = LU[bidx, p, :].clone()
        LU[:, k, :] = row_p
        LU[bidx[swap], p[swap], :] = row_k[swap]
        pivot = LU[:, k, k]
        safe_pivot = torch.where(pivot == 0, torch.ones_like(pivot), pivot)
        col = LU[:, k + 1 :, k]
        mult = torch.where(
            (pivot == 0).unsqueeze(-1),
            torch.zeros_like(col),
            col / safe_pivot.unsqueeze(-1),
        )
        LU[:, k + 1 :, k] = mult
        LU[:, k + 1 :, k + 1 :] -= mult.unsqueeze(-1) * LU[:, k : k + 1, k + 1 :]
    det = LU.diagonal(dim1=-2, dim2=-1).prod(dim=-1) * sign
    return det.reshape(batch_shape)


def _ref_det(A):
    if A.device.type == "npu":
        return _small_ops_det(A)
    # MKL's threaded LAPACK path hits a SLASWP parameter error and hangs on
    # batched det in this environment; single-threaded MKL is correct and fast.
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        batch = math.prod(A.shape[:-2])
        if A.dim() > 2 and batch > 0 and A.shape[-1] > 0:
            n = A.shape[-1]
            flat = A.reshape(batch, n, n)
            return torch.stack([torch.linalg.det(a) for a in flat]).reshape(
                A.shape[:-2]
            )
        return torch.linalg.det(A)
    finally:
        torch.set_num_threads(prev)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", DET_SHAPES)
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_random(shape, dtype):
    n = shape[-1]
    A = _scaled_randn(shape, dtype)

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", DET_BATCH_SHAPES)
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_random_batch(shape, dtype):
    n = shape[-1]
    A = _scaled_randn(shape, dtype)

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", [(4, 4), (16, 16), (2, 32, 32)])
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_positive_definite(shape, dtype):
    n = shape[-1]
    B = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    eye = torch.eye(n, dtype=dtype, device=flag_gems.device)
    A = (B @ B.transpose(-2, -1) + n * eye) / (2 * n)

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", [(2, 2), (4, 4), (2, 3, 3)])
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_negative_determinant(shape, dtype):
    n = shape[-1]
    A = torch.eye(n, dtype=dtype, device=flag_gems.device)
    A[[0, 1]] = A[[1, 0]]
    if len(shape) > 2:
        A = A.unsqueeze(0).expand(shape).contiguous()

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", [(4, 4), (2, 3, 3)])
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_diagonal(shape, dtype):
    n = shape[-1]
    diag = torch.arange(1, n + 1, dtype=dtype, device=flag_gems.device)
    diag[0] = -diag[0]
    A = torch.diag(diag)
    if len(shape) > 2:
        A = A.unsqueeze(0).expand(shape).contiguous()

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det
@pytest.mark.parametrize("shape", [(2, 2), (4, 4), (2, 3, 3)])
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_singular(shape, dtype):
    A = _scaled_randn(shape, dtype)
    A[..., 0, :] = A[..., 1, :]

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.linalg_det
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_empty(dtype):
    for shape in [(0, 0), (3, 0, 0)]:
        A = torch.empty(shape, dtype=dtype, device=flag_gems.device)

        ref_A = utils.to_reference(A)
        ref_out = _ref_det(ref_A)

        res_out = flag_gems.linalg_det(A)

        utils.gems_assert_close(res_out, ref_out, dtype)

    A = torch.empty((0, 3, 3), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.linalg_det(A)
    assert res_out.shape == (0,)
    assert res_out.dtype == dtype


@pytest.mark.linalg_det
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_non_contiguous(dtype):
    n = 16
    base = _scaled_randn((n, n), dtype)
    A = base.transpose(-2, -1)
    assert not A.is_contiguous()

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    res_out = flag_gems.linalg_det(A)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det
def test_linalg_det_errors():
    with pytest.raises((RuntimeError, ValueError)):
        flag_gems.linalg_det(torch.randn(3, 4, device=flag_gems.device))

    with pytest.raises((RuntimeError, ValueError)):
        flag_gems.linalg_det(torch.randn(3, device=flag_gems.device))


@pytest.mark.linalg_det_out
@pytest.mark.parametrize("shape", [(4, 4), (2, 3, 3), (2, 3, 16, 16), (128, 128)])
@pytest.mark.parametrize("dtype", DET_DTYPES)
def test_linalg_det_out(shape, dtype):
    n = shape[-1]
    A = _scaled_randn(shape, dtype)

    ref_A = utils.to_reference(A)
    ref_out = _ref_det(ref_A)

    out = torch.empty(shape[:-2], dtype=dtype, device=flag_gems.device)
    res = flag_gems.linalg_det_out(A, out=out)

    assert res.data_ptr() == out.data_ptr()
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=n)


@pytest.mark.linalg_det_out
def test_linalg_det_out_errors():
    A = torch.randn(4, 4, device=flag_gems.device)
    with pytest.raises((RuntimeError, ValueError)):
        flag_gems.linalg_det_out(
            A, out=torch.empty((), dtype=torch.int32, device=flag_gems.device)
        )

    with pytest.raises((RuntimeError, ValueError)):
        flag_gems.linalg_det_out(
            A, out=torch.empty((4,), dtype=A.dtype, device=flag_gems.device)
        )


@pytest.mark.linalg_det
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THEAD BF16 determinant")
@pytest.mark.parametrize("internal", [False, True])
@pytest.mark.parametrize(
    "case", ["pivot", "batched_singular_autocast", "4x4", "7x7_transposed", "33x33"]
)
def test_linalg_det_thead_bfloat16(internal, case):
    matrices = [
        [[0.0, 3.0, 5.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [0.0, 0.0, 1.0]],
        [[0.0, 1.0, 3.0], [2.0, 0.0, 1.0], [0.0, 1.0, 3.0]],
    ]
    if case in ("pivot", "batched_singular_autocast"):
        data = matrices[0] if case == "pivot" else matrices
        a_cpu = torch.tensor(data, dtype=torch.bfloat16)
        # Both rank-2 inputs have nonzero cofactors. The CPU reference
        # distinguishes exact-zero and residual-nonzero LU determinants.
    else:
        n = int(case.split("x")[0])
        generator = torch.Generator().manual_seed(17)
        a_cpu = (
            torch.randn((2, n, n), generator=generator) * 0.125 + torch.eye(n)
        ).roll(1, dims=-2).bfloat16()
        if case == "7x7_transposed":
            a_cpu = a_cpu.mT
    a = a_cpu.to(flag_gems.device).requires_grad_()
    reference = a_cpu.float().requires_grad_()
    aten_det = torch.ops.aten._linalg_det.default
    expected, expected_lu, expected_pivots = aten_det(reference)
    cotangent = torch.linspace(-0.75, 0.5, expected.numel()).reshape(expected.shape)
    (expected_grad,) = torch.autograd.grad(expected, reference, cotangent)
    op = aten_det if internal else torch.linalg.det

    with flag_gems.use_gems():
        with torch.autocast(
            device_type=a.device.type,
            dtype=torch.bfloat16,
            enabled=case == "batched_singular_autocast",
        ):
            result = op(a)
        value = result[0] if internal else result
        (grad,) = torch.autograd.grad(value, a, cotangent.to(a))

    if internal:
        result, lu, pivots = result
        assert not lu.requires_grad
        torch.testing.assert_close(lu.cpu(), expected_lu.bfloat16(), check_stride=True)
        torch.testing.assert_close(pivots.cpu(), expected_pivots)

    torch.testing.assert_close(result.cpu(), expected.bfloat16())
    torch.testing.assert_close(grad.cpu(), expected_grad.bfloat16())



@pytest.mark.linalg_det
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THEAD BF16 determinant")
@pytest.mark.parametrize("shape", [(3, 0, 0), (0, 3, 3)])
def test_linalg_det_thead_bfloat16_empty(shape):
    a = torch.empty(shape, dtype=torch.bfloat16, device=flag_gems.device)
    a.requires_grad_()
    ref = torch.ops.aten._linalg_det.default(a.cpu().float())
    expected, expected_lu, expected_pivots = ref

    with flag_gems.use_gems():
        det = torch.linalg.det(a)
        internal, lu, pivots = torch.ops.aten._linalg_det.default(a)
        (grad,) = torch.autograd.grad(det.sum(), a, allow_unused=True)

    assert grad is None
    torch.testing.assert_close(det.cpu(), expected.bfloat16())
    torch.testing.assert_close(internal.cpu(), expected.bfloat16())
    torch.testing.assert_close(lu.cpu(), expected_lu.bfloat16(), check_stride=True)
    torch.testing.assert_close(pivots.cpu(), expected_pivots)



@pytest.mark.linalg_det
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THEAD FP32 dispatch")
def test_linalg_det_thead_float32_autograd_fallback():
    a = torch.eye(3, dtype=torch.float32, device=flag_gems.device).requires_grad_()
    with flag_gems.use_gems():
        det = torch.linalg.det(a)
        assert det.grad_fn is not None
        (grad,) = torch.autograd.grad(det, a, allow_unused=True)
    assert grad is None
    assert det.item() == 1.0



@pytest.mark.linalg_det
@pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="THEAD BF16 determinant")
def test_flag_gems_linalg_det_thead_bfloat16_backward():
    a = torch.eye(3, dtype=torch.bfloat16, device=flag_gems.device).requires_grad_()
    det = flag_gems.linalg_det(a)
    (grad,) = torch.autograd.grad(det, a)
    torch.testing.assert_close(grad, a.detach())
