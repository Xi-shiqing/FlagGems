"""Materialize a contiguous tensor with two neighboring axes exchanged on PPU."""
import torch
import triton
import triton.language as tl

from flag_gems.ops.clone import clone as generic_clone
from flag_gems.runtime import torch_device_fn


@triton.jit
def _swap(src, dst, n, ROWS: tl.constexpr, COLS: tl.constexpr, WIDTH: tl.constexpr,
          BLOCK: tl.constexpr):
    flat = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = flat < n
    channel = flat % WIDTH
    cell = flat // WIDTH
    batch = cell // (ROWS * COLS)
    i = cell % ROWS
    j = cell // ROWS % COLS
    destination = ((batch * ROWS + i) * COLS + j) * WIDTH + channel
    value = tl.load(src + flat, mask, other=0)
    tl.store(dst + destination, value, mask)


def _copy_swapped(src):
    rows, cols, width = src.shape[-3:]
    n = src.numel()
    out = torch.empty_like(src, memory_format=torch.contiguous_format)
    block, warps = 4096, 8
    if src.dtype == torch.float32:
        block, warps = (512, 4) if width == 48 else (256, 4)
    with torch_device_fn.device(src.device):
        _swap[(triton.cdiv(n, block),)](
            src, out, n, rows, cols, width, block, num_warps=warps, num_stages=1
        )
    return out


class _SwappedClone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src):
        return _copy_swapped(src)

    @staticmethod
    def backward(ctx, grad):
        return grad


def try_swapped_clone(src, memory_format):
    if (
        memory_format != torch.contiguous_format
        or src.ndim not in (3, 4)
        or not src.is_cuda
        or src.layout != torch.strided
        or src.dtype not in (torch.float32, torch.bfloat16)
        or src.is_neg()
    ):
        return None
    rows, cols, width = src.shape[-3:]
    if (
        width not in (48, 256)
        or min(rows, cols) < 2
        or not 2**17 <= src.numel() <= 2**30
        or src.stride()[-3:] != (width, rows * width, 1)
        or (src.ndim == 4 and src.size(0) > 1 and src.stride(0) != rows * cols * width)
    ):
        return None
    if torch.is_grad_enabled() and src.requires_grad:
        return _SwappedClone.apply(src)
    return _copy_swapped(src)


def clone(inp, memory_format=None):
    out = try_swapped_clone(inp, memory_format)
    if out is not None:
        return out
    return generic_clone(inp, memory_format=memory_format)
