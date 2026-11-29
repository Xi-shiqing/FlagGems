# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch

from flag_gems.ops._linalg_det import _linalg_det as _generic_linalg_det_internal
from flag_gems.ops.linalg_det import linalg_det as _generic_linalg_det
from flag_gems.ops.linalg_lu_factor_ex import linalg_lu_factor_ex as _fp32_lu_factor_ex

logger = logging.getLogger(__name__)

_DET = torch.ops.aten._linalg_det.default
_AUTOGRAD_OTHER = torch._C.DispatchKeySet(torch._C.DispatchKey.AutogradOther)
_CUDA = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
_NATIVE = torch._C.DispatchKeySet(torch._C.DispatchKey.Undefined)
_LU_SOLVE = torch.ops.aten.linalg_lu_solve.default


def _det_with_lu(a):
    if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
        return _DET.redispatch(_NATIVE, a)
    if a.numel() == 0:
        det = torch.ones(a.shape[:-2], dtype=a.dtype, device=a.device)
        lu = torch.empty(a.shape, dtype=a.dtype, device=a.device).mT
        pivots = torch.empty(a.shape[:-1], dtype=torch.int32, device=a.device)
        return det, lu, pivots

    # ATen factors the transpose of a contiguous real matrix and returns
    # column-major LU. Use the functional LU so its Triton kernel allocates
    # its own row-major workspace instead of writing it into ATen's out buffer.
    lu, pivots, _ = _fp32_lu_factor_ex(a.mT if a.is_contiguous() else a)
    diagonal = lu.diagonal(dim1=-2, dim2=-1)
    identity_pivots = torch.arange(
        1, a.shape[-1] + 1, device=a.device, dtype=pivots.dtype
    )
    odd_swaps = ((pivots != identity_pivots).sum(-1) % 2) != 0
    magnitude = diagonal.prod(-1)
    det = torch.where(odd_swaps, -magnitude, magnitude)
    return det, lu.mT.contiguous().mT, pivots


def _cross(a, b):
    x, y, z = a.unbind(-1)
    u, v, w = b.unbind(-1)
    return torch.stack((y * w - z * v, z * u - x * w, x * v - y * u), dim=-1)


class _BFloat16Det(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        with torch.autocast(device_type=A.device.type, enabled=False):
            a = A.float()
            det, lu, pivots = _det_with_lu(a)
        lu_out = lu.to(A.dtype)
        ctx.save_for_backward(A, det, lu, pivots)
        ctx.mark_non_differentiable(lu_out, pivots)
        return det.to(A.dtype), lu_out, pivots

    @staticmethod
    def backward(ctx, grad, _grad_lu, _grad_pivots):
        A, det, lu, pivots = ctx.saved_tensors
        if A.numel() == 0:
            return None
        n = A.shape[-1]
        with torch.autocast(device_type=A.device.type, enabled=False):
            a = A.float()
            scale = grad.float()[..., None, None]
            if n == 1:
                result = _small_det_grad(det, scale, torch.ones_like(a))
            elif n == 2:
                x, y = a[..., 0, :].unbind(-1)
                z, w = a[..., 1, :].unbind(-1)
                cofactors = torch.stack((w, -z, -y, x), dim=-1).reshape(a.shape)
                result = _small_det_grad(det, scale, cofactors)
            elif n == 3:
                x, y, z = a.unbind(-2)
                first = _cross(y, z)
                cofactors = torch.stack((first, _cross(z, x), _cross(x, y)), dim=-2)
                result = _small_det_grad(det, scale, cofactors)
            else:
                # The native solve reads the same FP32 factors that produced det.
                # Match ATen's zero-pivot handling for exact singularity.
                zero_diag = lu.diagonal(dim1=-2, dim2=-1) == 0
                lu = lu + (zero_diag * torch.finfo(lu.dtype).eps).diag_embed()
                rhs = torch.eye(n, device=a.device, dtype=a.dtype) * (
                    det[..., None, None] * scale
                )
                result = _LU_SOLVE.redispatch(
                    _NATIVE, lu, pivots, rhs, adjoint=not a.is_contiguous()
                )
        return result.to(A.dtype)


def _small_det_grad(det, scale, cofactors):
    # ATen's first backward uses a zero RHS for an exactly singular matrix.
    # Use the numeric FP32 LU determinant. Roundoff can leave a nonzero
    # result for rank-deficient inputs, for which ATen still returns cofactors.
    result = scale * cofactors
    if not torch.is_grad_enabled():
        result = torch.where(det[..., None, None] == 0, 0.0, result)
    return result


def _bf16_det(A, *, autograd):
    if autograd:
        return _BFloat16Det.apply(A)
    with torch.autocast(device_type=A.device.type, enabled=False):
        det, lu, pivots = _det_with_lu(A.float())
    return det.to(A.dtype), lu.to(A.dtype), pivots


def _linalg_det(A):
    if A.dtype != torch.bfloat16:
        return _generic_linalg_det_internal(A)

    logger.debug("GEMS_THEAD _LINALG_DET BF16")
    return _bf16_det(A, autograd=False)


def _linalg_det_autograd(A):
    if A.dtype != torch.bfloat16:
        return _DET.redispatch(_AUTOGRAD_OTHER | _CUDA, A)

    logger.debug("GEMS_THEAD _LINALG_DET BF16")
    return _bf16_det(A, autograd=True)


def linalg_det(A):
    if A.dtype != torch.bfloat16:
        return _generic_linalg_det(A)

    logger.debug("GEMS_THEAD LINALG_DET BF16")
    return _bf16_det(A, autograd=torch.is_grad_enabled() and A.requires_grad)[0]
