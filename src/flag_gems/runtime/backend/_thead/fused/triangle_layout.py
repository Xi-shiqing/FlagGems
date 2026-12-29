"""Transpose FP32 triangle products into the contiguous LayerNorm layout."""

import torch
import triton
import triton.language as tl


@triton.jit
def _triangle_layout(
    src,
    dst,
    heads,
    width,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    tiles = tl.cdiv(width, BLOCK_W)
    pid = tl.program_id(0)
    h = (pid // tiles) * BLOCK_H + tl.arange(0, BLOCK_H)
    w = (pid % tiles) * BLOCK_W + tl.arange(0, BLOCK_W)
    valid = (h[:, None] < heads) & (w[None, :] < width)
    x = tl.load(src + h[:, None] * width + w[None, :], valid, other=0.0)

    offset = w[:, None] * heads + h[None, :]
    output_valid = (w[:, None] < width) & (h[None, :] < heads)
    tl.store(dst + offset, tl.trans(x), output_valid)


def try_triangle_layout(z):
    """Reorder an FP32 [H,N,C] BMM result for inference, or return None.

    The returned FP32 tensor has the original shape with heads stored densely.
    The model's following permute(1, 2, 0) then yields contiguous [N,C,H].
    """
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or type(z) is not torch.Tensor
        or z.requires_grad
        or not z.is_cuda
        or z.layout != torch.strided
        or z.is_nested
        or z.dtype != torch.float32
        or z.ndim != 3
        or not z.is_contiguous()
        or z.is_neg()
        or z.has_names()
        or not 0 < z.numel() < 2**31
    ):
        return None
    heads, rows, cols = z.shape
    width = rows * cols
    block_h = min(32, triton.next_power_of_2(heads))
    block_w = min(64, triton.next_power_of_2(width))
    grid = (triton.cdiv(heads, block_h) * triton.cdiv(width, block_w),)
    output = torch.empty((rows, cols, heads), device=z.device, dtype=z.dtype)
    with torch.cuda.device(z.device):
        _triangle_layout[grid](
            z, output, heads, width, block_h, block_w, num_warps=4, num_stages=1
        )
    # A singleton axis needs no transpose. Match the strides that PyTorch
    # preserves when contiguous() returns its input unchanged.
    if heads == 1 or width == 1:
        return output.view(z.shape)
    return output.permute(2, 0, 1)
