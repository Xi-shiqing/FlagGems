import torch
import triton
import triton.language as tl

from flag_gems.ops.to import _to_copy_func, _to_copy_impl
from flag_gems.runtime import torch_device_fn


@triton.jit
def _bf16_cast_kernel(src, dst, n, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + index, mask=index < n, other=0)
    tl.store(dst + index, value.to(dst.dtype.element_ty), mask=index < n)


def can_cast_storage_order(src, dst):
    # A dense permutation covers the entire storage interval exactly once.
    # Equal strides give each logical element the same offset in both tensors.
    return (
        src.numel() >= 8192
        and src.stride() == dst.stride()
        and torch.ops.aten.is_non_overlapping_and_dense.default(src)
    )


def _bf16_cast(src, *, out0):
    n = src.numel()
    if (
        (src.dtype, out0.dtype)
        not in ((torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16))
        or not 1 <= n <= 2**30
        or not src.is_cuda
        or src.device != out0.device
        or src.shape != out0.shape
        or src.is_neg()
        or out0.is_neg()
    ):
        return _to_copy_func(src, out0=out0)

    if not (
        src.is_contiguous() and out0.is_contiguous()
    ) and not can_cast_storage_order(src, out0):
        return _to_copy_func(src, out0=out0)

    block = 4096
    if n <= 1024:
        block = 1024
    elif n >= 8_000_000 and out0.dtype == torch.bfloat16:
        block = 512
    with torch_device_fn.device(src.device):
        _bf16_cast_kernel[(triton.cdiv(n, block),)](
            src,
            out0,
            n,
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    return out0


def to_copy(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    return _to_copy_impl(
        x,
        _bf16_cast,
        dtype=dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
        memory_format=memory_format,
    )
