"""Evaluate BF16 SiLU with FP32 exponential and round-to-nearest division."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _forward(X, Y, N, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    raw = tl.load(X + i, i < N, 0.0)
    x = raw.to(tl.float32)
    result = tl.div_rn(x, 1.0 + libdevice.exp(-x))
    word = raw.to(tl.uint16, bitcast=True)
    magnitude = word & 32767
    # In the first two BF16 exponent bins the FP32 denominator rounds to two.
    # Halve the input in minimum-subnormal units and round ties to even.
    half = (magnitude >> 1) + ((magnitude & 3) == 3).to(tl.uint16)
    regular = result.to(tl.bfloat16).to(tl.uint16, bitcast=True)
    chosen = tl.where(magnitude <= 255, (word & 32768) | half, regular).to(tl.uint16)
    tl.store(Y + i, chosen.to(tl.bfloat16, bitcast=True), i < N)


@contextmanager
def install():
    module = import_module("flag_gems.ops.silu")
    modules = {module}
    for mod in tuple(sys.modules.values()):
        if str(getattr(mod, "__file__", "")).endswith("/flag_gems/ops/silu.py"):
            modules.add(mod)
    hits = Counter()

    def route(old):
        def call(x, *args, **kw):
            out = kw.get("out0")
            if (
                args
                or set(kw) - {"out0"}
                or torch.is_grad_enabled()
                or torch.autograd.forward_ad._current_level >= 0
                or torch._C._are_functorch_transforms_active()
                or type(x) is not torch.Tensor
                or x.has_names()
                or x.layout != torch.strided
                or not x.is_cuda
                or not x.is_contiguous()
                or x.is_neg()
                or x.dtype != torch.bfloat16
                or not x.numel()
                or (out is not None and out is not x)
            ):
                return old(x, *args, **kw)
            dst = torch.empty_like(x) if out is None else out
            with torch.cuda.device(x.device):
                _forward[(triton.cdiv(x.numel(), 1024),)](
                    x, dst, x.numel(), 1024, num_warps=4
                )
            hits["in_place" if out is not None else "out_of_place"] += 1
            return dst

        return call

    with ExitStack() as stack:
        for mod in modules:
            stack.enter_context(
                patch.object(mod, "silu_forward", route(mod.silu_forward))
            )
        yield hits
