"""Compute layer normalization and both saved statistics in tiled PPU rows."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.native_layer_norm import (
    native_layer_norm as generic_native_layer_norm,
)
from flag_gems.runtime import torch_device_fn


@triton.jit(do_not_specialize=["eps"])
def tiled_norm(
    x,
    weight,
    bias,
    out,
    mean,
    rstd,
    rows,
    width: tl.constexpr,
    eps,
    ROW_TILE: tl.constexpr,
    COL_TILE: tl.constexpr,
):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, COL_TILE)
    valid = (row[:, None] < rows) & (col[None, :] < width)
    offset = row[:, None] * width + col[None, :]
    values = tl.load(x + offset, mask=valid, other=0.0).to(tl.float32)
    row_mean = tl.sum(values, 1) / width
    centered = values - row_mean[:, None]
    if width <= 64 and width > 1:
        # Tiny mean errors are amplified on nearly constant rows. Correct
        # the residual directly, excluding padding. Adding the correction
        # back to a rounded mean can lose it a second time.
        residual = tl.sum(tl.where(valid, centered, 0.0), 1) / width
        centered = centered - residual[:, None]
    variance = tl.sum(tl.where(valid, centered * centered, 0.0), 1) / width
    inv_std = tl.math.rsqrt(variance + eps)
    if mean is not None:
        tl.store(mean + row, row_mean, mask=row < rows)
        tl.store(rstd + row, inv_std, mask=row < rows)
    if weight is None:
        scale = 1.0
    else:
        scale = tl.load(weight + col, mask=col < width, other=0)[None, :]
    if bias is None:
        shift = 0.0
    else:
        shift = tl.load(bias + col, mask=col < width, other=0)[None, :]
    result = centered * inv_std[:, None] * scale + shift
    tl.store(out + offset, result, mask=valid)


def try_row_norm(x, shape, weight, bias, eps, *, output_only=False):
    if (
        x.dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or not x.is_contiguous()
        or x.is_neg()
        or len(shape) != 1
        or x.ndim == 0
        or x.shape[-1] != shape[0]
        or shape[0] not in (128, 256, 384, 768)
        or not 1 <= x.numel() <= (1 << 30)
    ):
        return None
    width = shape[0]
    rows = x.numel() // width
    if rows < 128 or (width == 256 and rows < 4096) or (width == 768 and rows < 512):
        return None
    if any(
        affine is not None
        and (
            affine.dtype != x.dtype
            or affine.device != x.device
            or affine.shape != (width,)
            or not affine.is_contiguous()
            or affine.is_neg()
        )
        for affine in (weight, bias)
    ):
        return None
    row_tile, warps = 1, 4
    if width == 128:
        if rows >= 4096 or x.dtype == torch.bfloat16:
            row_tile = 16
        else:
            warps = 1
    y = torch.empty_like(x)
    mean = rstd = None
    if not output_only:
        stat_shape = (*x.shape[:-1], 1)
        mean = torch.empty(stat_shape, dtype=x.dtype, device=x.device)
        rstd = torch.empty_like(mean)
    with torch_device_fn.device(x.device):
        tiled_norm[(triton.cdiv(rows, row_tile),)](
            x,
            weight,
            bias,
            y,
            mean,
            rstd,
            rows,
            width,
            eps,
            row_tile,
            triton.next_power_of_2(width),
            num_warps=warps,
            num_stages=1,
        )
    return y if output_only else (y, mean, rstd)


def try_output_norm(x, shape, weight, bias, eps):
    """Normalize PPU rows when the caller needs only the output and no autograd state."""
    if torch.is_grad_enabled() or torch.autograd.forward_ad._current_level >= 0:
        return None
    if torch._C._are_functorch_transforms_active() or any(
        type(t) not in (torch.Tensor, torch.nn.Parameter) or t.has_names()
        for t in (x, weight, bias)
        if t is not None
    ):
        return None
    return try_row_norm(x, shape, weight, bias, eps, output_only=True)


def native_layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    result = try_row_norm(input, normalized_shape, weight, bias, eps)
    if result is not None:
        return result
    return generic_native_layer_norm(input, normalized_shape, weight, bias, eps)


def try_narrow_inference_norm(x, shape, weight, bias, eps):
    """Normalize many short FP32 rows without writing unused training statistics."""
    if (
        len(shape) != 1
        or not 1 <= shape[0] <= 64
        or torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or type(x) is not torch.Tensor
        or not x.is_cuda
        or not 32768 <= x.numel() <= 2**30
        or x.ndim == 0
        or x.shape[-1] != shape[0]
    ):
        return None
    for index, t in enumerate((x, weight, bias)):
        if t is None:
            continue
        if (
            type(t) not in (torch.Tensor, torch.nn.Parameter)
            or t.device != x.device
            or t.layout != torch.strided
            or t.dtype != torch.float32
            or t.is_neg()
            or t.has_names()
            or not t.is_contiguous()
            or (index != 0 and t.shape != tuple(shape))
        ):
            return None
    width = shape[0]
    rows = x.numel() // width
    cols = triton.next_power_of_2(width)
    tile = 1024 // cols
    y = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        tiled_norm[(triton.cdiv(rows, tile),)](
            x,
            weight,
            bias,
            y,
            None,
            None,
            rows,
            width,
            eps,
            tile,
            cols,
            num_warps=4,
            num_stages=1,
        )
    return y
