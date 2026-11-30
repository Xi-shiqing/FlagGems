"""Equal-shape floating-point addition on contiguous PPU storage."""
import torch
import triton
import triton.language as tl

from flag_gems.ops.add import add as generic_add
from flag_gems.runtime import torch_device_fn


@triton.jit
def _add_dense(a, b, out, size, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offset < size
    x = tl.load(a + offset, mask=mask, other=0).to(tl.float32)
    y = tl.load(b + offset, mask=mask, other=0).to(tl.float32)
    tl.store(out + offset, x + y, mask=mask)


def try_dense_add(a, b):
    if (not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor)
            or a.dtype not in (torch.float32, torch.bfloat16) or a.dtype != b.dtype
            or not a.is_cuda or a.device != b.device or a.shape != b.shape
            or not a.is_contiguous() or not b.is_contiguous() or a.is_neg() or b.is_neg()):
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
        _add_dense[(triton.cdiv(size, block),)](
            a, b, out, size, BLOCK=block, num_warps=warps, num_stages=1
        )
    return out


def add(A, B, *, alpha=1):
    if type(alpha) in (int, float) and alpha == 1:
        out = try_dense_add(A, B)
        if out is not None:
            return out
    return generic_add(A, B, alpha=alpha)
