"""Add the Protenix padding mask directly in compact atom attention windows."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit(do_not_specialize=["length", "windows"])
def _window_bias(
    bias,
    output,
    length,
    windows,
    rows,
    STRIDES: tl.constexpr,
    QUERIES: tl.constexpr,
    KEYS: tl.constexpr,
    TILE: tl.constexpr,
    WIDTH: tl.constexpr,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    col = tl.arange(0, WIDTH)
    block = row // QUERIES
    window = block % windows
    head = block // windows
    q = row % QUERIES
    # Each KV window starts half the extra width to the left of its queries.
    k = window[:, None] * QUERIES + col[None, :] - (KEYS - QUERIES) // 2
    inside = ((window * QUERIES + q)[:, None] < length) & (k >= 0) & (k < length)
    offset = head * STRIDES[0] + window * STRIDES[1] + q * STRIDES[2]
    src = offset[:, None] + col[None, :] * STRIDES[3]
    valid = (row[:, None] < rows) & (col[None, :] < KEYS)
    scores = tl.load(bias + src, valid, other=0.0)
    mask = tl.where(inside, 0.0, -1.0e10)
    tl.store(output + row[:, None] * KEYS + col[None, :], mask + scores, valid)


def try_local_attention_bias(bias, length, queries, keys):
    """Return contiguous [1,H,W,Q,K] FP32 bias with the standard finite padding."""
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or type(bias) is not torch.Tensor
        or not bias.is_cuda
        or bias.dtype != torch.float32
        or bias.layout != torch.strided
        or bias.is_neg()
        or bias.has_names()
        or not 0 < queries <= keys <= 1024
        or queries % 2
        or keys % 2
        or not 0 < length < 2**30
        or bias.ndim != 5
        or bias.shape[0] != 1
        or bias.shape[2:] != (triton.cdiv(length, queries), queries, keys)
        or not 0 < bias.numel() < 2**30
        or sum((n - 1) * s for n, s in zip(bias.shape, bias.stride())) >= 2**31
    ):
        return None
    rows = bias.numel() // keys
    width = triton.next_power_of_2(keys)
    tile = min(32, 1024 // width)
    out = torch.empty(bias.shape, device=bias.device, dtype=bias.dtype)
    with torch_device_fn.device(bias.device):
        _window_bias[(triton.cdiv(rows, tile),)](
            bias,
            out,
            length,
            bias.size(2),
            rows,
            bias.stride()[1:],
            queries,
            keys,
            tile,
            width,
            num_warps=4,
            num_stages=1,
        )
    return out
