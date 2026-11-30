"""Dense multiplication and contiguous leading-batch broadcasts on T-Head PPU."""
import torch
import triton
import triton.language as tl

from flag_gems.ops.mul import mul as generic_mul
from flag_gems.runtime import torch_device_fn
from .dense_binary import try_dense_binary


@triton.jit(do_not_specialize=["scalar"])
def _scale(x, scalar, out, n, BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + off, mask=off < n, other=0)
    tl.store(out + off, value * scalar, mask=off < n)


@triton.jit
def _mul_batch(a, b, out, n, INNER: tl.constexpr, LEFT_SMALL: tl.constexpr,
               BLOCK: tl.constexpr):
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inner = off % INNER
    x = tl.load(a + (inner if LEFT_SMALL else off), mask=off < n, other=0)
    y = tl.load(b + (off if LEFT_SMALL else inner), mask=off < n, other=0)
    tl.store(out + off, x * y, mask=off < n)


def try_dense_mul(a, b):
    return try_dense_binary(a, b, add=False)


def _dense(t):
    return (isinstance(t, torch.Tensor) and t.is_cuda
            and t.dtype in (torch.float32, torch.bfloat16)
            and t.is_contiguous() and not t.is_neg())


def try_broadcast_mul(a, b):
    if type(a) in (float, int) or type(b) in (float, int):
        x, scalar = (a, b) if isinstance(a, torch.Tensor) else (b, a)
        if not _dense(x) or not 1 <= x.numel() <= 2**30:
            return None
        if type(scalar) is int and abs(scalar) > 2**24:
            return None
        size = x.numel()
        block = 1024 if x.dtype == torch.bfloat16 or size < (1 << 22) else 256
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        with torch_device_fn.device(x.device):
            _scale[(triton.cdiv(size, block),)](
                x, scalar, out, size, BLOCK=block, num_warps=4, num_stages=1
            )
        return out
    if not _dense(a) or not _dense(b) or a.device != b.device or a.dtype != b.dtype:
        return None
    if a.ndim != 3 or b.ndim != 3 or a.shape[1:] != b.shape[1:]:
        return None
    left_small = a.shape[0] == 1
    small, full = (a, b) if left_small else (b, a)
    if small.shape[0] != 1 or full.shape[0] <= 1 or not 1 <= full.numel() <= 2**30:
        return None
    out = torch.empty_like(full, memory_format=torch.contiguous_format)
    n = full.numel()
    block = 512
    with torch_device_fn.device(full.device):
        _mul_batch[(triton.cdiv(n, block),)](
            a, b, out, n, small.numel(), left_small, block, num_warps=4, num_stages=1
        )
    return out


def mul(A, B, *, out=None):
    if out is None:
        result = try_dense_mul(A, B)
        if result is not None:
            return result
        result = try_broadcast_mul(A, B)
        if result is not None:
            return result
    return generic_mul(A, B, out=out)
