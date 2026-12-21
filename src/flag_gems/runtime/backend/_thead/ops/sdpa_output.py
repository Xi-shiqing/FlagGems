"""PPU math SDPA for forward calls whose public result is just the output."""

import torch
import triton

from flag_gems.ops._scaled_dot_product_attention_math import _sdpa_math_kernel
from flag_gems.runtime import torch_device_fn

from .sdpa_tf32_output import _fits_offset, try_packed_tf32

_MIN_WEIGHT_BYTES = 256 * 1024**2


def _stream_output(query, key, value, scale):
    batch, heads, rows, dim = query.shape
    cols = key.size(2)
    # Reuse keys and values across more queries when at least two waves of
    # independent blocks remain to fill the device.
    units = torch.cuda.get_device_properties(query.device).multi_processor_count
    wide = dim <= 64 and triton.cdiv(rows, 128) * batch * heads >= 2 * units
    block_m = 128 if wide else 32
    out = torch.empty_like(query)
    unused_strides = (0, 0, 0, 0)
    with torch_device_fn.device(query.device):
        _sdpa_math_kernel[triton.cdiv(rows, block_m), batch * heads](
            query,
            key,
            value,
            query,
            out,
            out,
            dim**-0.5 if scale is None else scale,
            *query.stride(),
            *key.stride(),
            *value.stride(),
            *unused_strides,
            *out.stride(),
            *unused_strides,
            rows,
            cols,
            HEADS=heads,
            HEAD_DIM=dim,
            BLOCK_D=triton.next_power_of_2(dim),
            BLOCK_M=block_m,
            BLOCK_N=32,
            IS_CAUSAL=False,
            HAS_ATTN_MASK=False,
            STORE_WEIGHTS=False,
        )
    return out


# Scoped inference policies may provide an ordered reduction.
_extra_output = None


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    *,
    scale=None,
    enable_gqa=False,
):
    if query.dtype == torch.float32:
        result = try_packed_tf32(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
        )
        if result is not None:
            return result
    if _extra_output is not None:
        custom = _extra_output(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa
        )
        if custom is not None:
            return custom
    tensors = (query, key, value)
    cuda = torch.backends.cuda
    if (
        query.dtype == torch.bfloat16
        and key.dtype == value.dtype == query.dtype
        and all(t.layout == torch.strided and not t.is_nested for t in tensors)
        and query.ndim == key.ndim == value.ndim == 4
        and query.shape[:2] == key.shape[:2]
        and key.shape == value.shape
        and 16 <= query.size(-1) == key.size(-1) <= 256
        and query.device == key.device == value.device
        and query.is_cuda
        and attn_mask is None
        and dropout_p == 0
        and not is_causal
        and not enable_gqa
        and query.size(0)
        * query.size(1)
        * query.size(2)
        * key.size(2)
        * query.element_size()
        >= _MIN_WEIGHT_BYTES
        and query.size(0) * query.size(1) <= 65535
        and torch.autograd.forward_ad._current_level < 0
        and not (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        and all(not t.is_neg() and _fits_offset(t) for t in tensors)
        and cuda.math_sdp_enabled()
        and not cuda.flash_sdp_enabled()
        and not cuda.mem_efficient_sdp_enabled()
        and not cuda.cudnn_sdp_enabled()
    ):
        return _stream_output(query, key, value, scale)

    # Let ATen select its normal backend and retain the existing autograd graph.
    composite = torch._C.DispatchKeySet(torch._C.DispatchKey.CompositeImplicitAutograd)
    return torch.ops.aten.scaled_dot_product_attention.default.redispatch(
        composite,
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale=scale,
        enable_gqa=enable_gqa,
    )
