import torch

from flag_gems.ops.linalg_lu_factor_ex import (
    LinalgLUFactorExResult,
    _resolve_linalg_lu_factor_ex_out_args,
    linalg_lu_factor_ex as _linalg_lu_factor_ex,
    linalg_lu_factor_ex_out as _linalg_lu_factor_ex_out,
)

# Reach ATen's generated Autograd kernel through its AutogradOther alias.
# Its redispatch then reaches the registered CUDA kernel on T-Head.
_LU_AUTOGRAD_KEYS = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA).add(
    torch._C.DispatchKey.AutogradOther
)


def linalg_lu_factor_ex_autograd(A, *, pivot=True, check_errors=False):
    # The generated backward must save FP32 factors for the triangular solves.
    compute_input = A.float() if A.dtype == torch.bfloat16 else A
    lu, pivots, info = torch.ops.aten.linalg_lu_factor_ex.default.redispatch(
        _LU_AUTOGRAD_KEYS, compute_input, pivot=pivot, check_errors=check_errors
    )
    return LinalgLUFactorExResult(lu.to(A.dtype), pivots, info)


def linalg_lu_factor_ex(A, *, pivot=True, check_errors=False):
    compute_input = A.float() if A.dtype == torch.bfloat16 else A
    lu, pivots, info = _linalg_lu_factor_ex(
        compute_input, pivot=pivot, check_errors=check_errors
    )
    return LinalgLUFactorExResult(lu.to(A.dtype), pivots, info)


def linalg_lu_factor_ex_out(
    A, *, pivot=True, check_errors=False, LU=None, pivots=None, info=None, out=None
):
    if A.dtype != torch.bfloat16:
        return _linalg_lu_factor_ex_out(
            A,
            pivot=pivot,
            check_errors=check_errors,
            LU=LU,
            pivots=pivots,
            info=info,
            out=out,
        )

    outputs = _resolve_linalg_lu_factor_ex_out_args(LU, pivots, info, out)
    for tensor, dtype in zip(outputs, (A.dtype, torch.int32, torch.int32)):
        if tensor.dtype != dtype or tensor.device != A.device:
            raise RuntimeError(
                "torch.linalg.lu_factor_ex: expected out tensors on the input device "
                "with dtypes bfloat16, int32, and int32"
            )
    result = _linalg_lu_factor_ex(A.float(), pivot=pivot, check_errors=check_errors)
    for tensor, value in zip(outputs, result):
        tensor.resize_(value.shape).copy_(value)
    return LinalgLUFactorExResult(*outputs)
