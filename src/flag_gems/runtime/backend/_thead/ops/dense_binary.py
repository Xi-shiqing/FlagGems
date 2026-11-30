"""Contiguous FP32 and BF16 binary operations for T-Head PPU."""
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _dense_binary(a, b, out, size, BLOCK: tl.constexpr, ADD: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < size
    x = tl.load(a + offset, mask=mask, other=0).to(tl.float32)
    y = tl.load(b + offset, mask=mask, other=0).to(tl.float32)
    value = x + y if ADD else x * y
    tl.store(out + offset, value, mask=mask)


def try_dense_binary(a, b, *, add):
    if (
        not isinstance(a, torch.Tensor)
        or not isinstance(b, torch.Tensor)
        or a.dtype not in (torch.float32, torch.bfloat16)
        or a.dtype != b.dtype
        or not a.is_cuda
        or a.device != b.device
        or a.shape != b.shape
        or not a.is_contiguous()
        or not b.is_contiguous()
        or a.is_neg()
        or b.is_neg()
    ):
        return None
    size = a.numel()
    if not 1 <= size <= 2**30:
        return None

    block, warps = 512, 4
    if size <= 1024:
        block, warps = 1024, 8
    elif size >= 2**22:
        block, warps = (256, 4) if a.dtype == torch.float32 else (1024, 8)
    out = torch.empty_like(a, memory_format=torch.contiguous_format)
    with torch_device_fn.device(a.device):
        _dense_binary[(triton.cdiv(size, block),)](
            a, b, out, size, BLOCK=block, ADD=add, num_warps=warps, num_stages=1
        )
    return out
