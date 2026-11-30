"""Preserve the PPU FP32 sigmoid rounding used by the validated model path."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops.sigmoid import sigmoid as _generic_sigmoid
from flag_gems.ops.sigmoid import sigmoid_ as _generic_sigmoid_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import full_write_allocation, pointwise_dynamic, tl_extra_shim
from flag_gems.utils.triton_lang_extension import div_rn


exp2 = tl_extra_shim.exp2


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def _sigmoid_rn(x):
    return div_rn(1.0, 1.0 + libdevice.exp(-x.to(tl.float32)))


@triton.jit
def _sigmoid_contiguous(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(x + offsets, mask=offsets < n, other=0.0).to(tl.float32)
    result = div_rn(1.0, 1.0 + libdevice.exp(-values))
    tl.store(out + offsets, result, mask=offsets < n)


def _run(x, out=None):
    if x.is_contiguous() and x.ndim >= 1 and x.numel() >= (1 << 18) and not x.requires_grad:
        if out is None:
            out = full_write_allocation.empty_like(x)
        n = x.numel()
        block = 512 if n < (1 << 20) else 2048
        with torch_device_fn.device(x.device):
            _sigmoid_contiguous[(triton.cdiv(n, block),)](
                x, out, n, BLOCK=block, num_warps=4 if block == 512 else 8
            )
        return out
    if out is None:
        return _sigmoid_rn(x)
    return _sigmoid_rn(x, out0=out)


@triton.jit
def _dense_forward(x, out, n, BLOCK: tl.constexpr, STRICT: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(x + offset, mask=offset < n, other=0).to(tl.float32)
    if STRICT:
        result = div_rn(1.0, 1.0 + libdevice.exp(-value))
    else:
        log2e: tl.constexpr = 1.4426950408889634
        result = 1.0 / (1.0 + exp2(-value * log2e))
    tl.store(out + offset, result, mask=offset < n)


def _dense_sigmoid(x):
    size = x.numel()
    strict = x.dtype == torch.float32
    if strict:
        block = 128 if size < 200000 else 256
    else:
        block = 512 if size < (1 << 22) else 1024
    out = torch.empty_like(x)
    with torch_device_fn.device(x.device):
        _dense_forward[(triton.cdiv(size, block),)](
            x, out, size, BLOCK=block, STRICT=strict, num_warps=4, num_stages=1
        )
    return out


class _DenseSigmoid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        out = _dense_sigmoid(x)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (out,) = ctx.saved_tensors
        return torch.ops.aten.sigmoid_backward.default(grad_output, out)


def try_dense_sigmoid(x):
    if (
        x.dtype not in (torch.float32, torch.bfloat16)
        or not x.is_cuda
        or not x.is_contiguous()
        or not (1 << 16) <= x.numel() <= (1 << 30)
        or x.is_neg()
    ):
        return None
    if torch.is_grad_enabled() and x.requires_grad:
        return _DenseSigmoid.apply(x)
    return _dense_sigmoid(x)


def sigmoid(self):
    result = try_dense_sigmoid(self)
    if result is not None:
        return result
    if self.dtype == torch.float32:
        return _run(self)
    return _generic_sigmoid(self)


def sigmoid_(self):
    if self.dtype == torch.float32:
        return _run(self, self)
    return _generic_sigmoid_(self)
