"""Use data-dependent BF16 rounding intervals for both gated matrix products."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.triton_lang_extension import div_rn

from .group_rz13 import _aligned
from .packed_group import _compact
from .signed_gate_sfu import _sigmoid, constants

exp2 = tl_extra_shim.exp2


@triton.jit
def _project_gate(
    x,
    y,
    w,
    v,
    mask,
    output,
    flags,
    rows,
    width: tl.constexpr,
    depth: tl.constexpr,
    shared: tl.constexpr,
    masked: tl.constexpr,
    fp32_output: tl.constexpr,
    rm: tl.constexpr,
    cn: tl.constexpr,
    bk: tl.constexpr,
):
    r = tl.program_id(0) * rm + tl.arange(0, rm)
    c = tl.program_id(1) * cn + tl.arange(0, cn)
    dk = tl.arange(0, bk)
    value = tl.zeros((rm, cn), tl.float32)
    gate = tl.zeros((rm, cn), tl.float32)
    value_radius = tl.zeros((rm, cn), tl.float32)
    gate_radius = tl.zeros((rm, cn), tl.float32)
    for step in range(tl.cdiv(depth, bk)):
        k = step * bk + dk
        ip = r[:, None] * depth + k[None, :]
        wp = c[:, None] * depth + k[None, :]
        imask = (r[:, None] < rows) & (k[None, :] < depth)
        wmask = (c[:, None] < width) & (k[None, :] < depth)
        left = tl.load(x + ip, imask, 0.0)
        right = left if shared else tl.load(y + ip, imask, 0.0)
        p = tl.load(w + wp, wmask, 0.0)
        g = tl.load(v + wp, wmask, 0.0)
        value_radius += tl.abs(value) + tl.dot(tl.abs(left), tl.trans(tl.abs(p)))
        gate_radius += tl.abs(gate) + tl.dot(tl.abs(right), tl.trans(tl.abs(g)))
        value = tl.dot(left, tl.trans(p), value)
        gate = tl.dot(right, tl.trans(g), gate)
    tl.static_assert(fp32_output)
    if fp32_output:
        activation = div_rn(1.0, 1.0 + libdevice.exp(-gate))
        result = value * activation
    else:
        value = value.to(tl.bfloat16).to(tl.float32)
        gate = gate.to(tl.bfloat16).to(tl.float32)
        activation = (1.0 / (1.0 + exp2(-gate * 1.4426950408889634))).to(tl.bfloat16)
        result = (value * activation.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if masked:
        factor = tl.load(mask + r, r < rows, 0.0).to(tl.bfloat16)
        result *= factor[:, None].to(tl.float32)
    # Each group truncates aligned products and its running sum. Bound the
    # absolute error before multiplying by the local sigmoid derivative.
    # Experimental interval for 16-term BF16 groups. Verify by forcing
    # each output through the integer path as a separate benchmark.
    # Each term includes the incoming accumulator and the local absolute dot.
    u = 1.1920928955078125e-7 * (6 * tl.cdiv(bk, 16)) * 1.001
    dv = u * value_radius
    dg = u * gate_radius
    # sigmoid'(x+d) <= sigmoid'(x)*exp(abs(d)), globally <= 1/4.
    # exp(d) <= 1 + 2d on [0, 0.5]. This keeps the derivative
    # estimate accurate for small perturbations, especially near saturation.
    slope = tl.where(
        dg < 0.5,
        tl.minimum(0.25, (1.0 + 2.0 * dg) * activation * (1.0 - activation) + 2e-7),
        0.25,
    )
    ds = slope * dg + 4e-7 * activation
    radius = dv * activation + (tl.abs(value) + dv) * ds
    if masked:
        radius *= tl.abs(factor[:, None].to(tl.float32))
    radius += 2e-7 * tl.abs(result)
    mag = tl.abs(result)
    bits = mag.to(tl.uint32, bitcast=True)
    mid = ((bits & 0xFFFF0000) | 0x8000).to(tl.float32, bitcast=True)
    hi = bits >> 16
    prev = (((tl.maximum(hi, 1) - 1) << 16) | 0x8000).to(tl.float32, bitcast=True)
    selected = (
        (tl.minimum(tl.abs(mag - mid), tl.abs(mag - prev)) <= radius)
        & (radius > 0.0)
        & (bits < 0x7F800000)
    )
    tl.store(
        flags + r[:, None] * width + c[None, :],
        selected,
        (r[:, None] < rows) & (c[None, :] < width),
    )
    tl.store(
        output + r[:, None] * width + c[None, :],
        result.to(tl.bfloat16),
        (r[:, None] < rows) & (c[None, :] < width),
    )


@triton.jit
def _fix(
    x,
    y,
    w,
    v,
    mask,
    out,
    indices,
    counts,
    TABLE,
    width: tl.constexpr,
    depth: tl.constexpr,
    shared: tl.constexpr,
    masked: tl.constexpr,
    page: tl.constexpr,
    block: tl.constexpr,
):
    pg = tl.program_id(0)
    count = tl.load(counts + pg).to(tl.int32)
    lanes = tl.arange(0, block)
    for base in range(tl.cdiv(count, block)):
        pos = base * block + lanes
        live = pos < count
        idx = pg * page + tl.load(indices + pg * page + pos, live, 0).to(tl.int32)
        r = idx // width
        c = idx % width
        value = tl.full((block,), 0.0, tl.float32)
        gate = tl.full((block,), 0.0, tl.float32)
        for group in range(tl.cdiv(depth, 16)):
            k = group * 16 + tl.arange(0, 16)
            valid = live[:, None] & (k[None, :] < depth)
            left = tl.load(x + r[:, None] * depth + k[None, :], valid, 0.0)
            right = (
                left
                if shared
                else tl.load(y + r[:, None] * depth + k[None, :], valid, 0.0)
            )
            weight = tl.load(w + c[:, None] * depth + k[None, :], valid, 0.0)
            wg = tl.load(v + c[:, None] * depth + k[None, :], valid, 0.0)
            value = _aligned(value, left, weight)
            gate = _aligned(gate, right, wg)
        result = value * _sigmoid(gate, TABLE)
        if masked:
            result *= tl.load(mask + r, live, 0.0).to(tl.bfloat16).to(tl.float32)
        tl.store(out + idx, result.to(tl.bfloat16), live)


def fused(x, y, w, g, mask, fp32):
    if (
        not fp32
        or x.ndim < 2
        or x.shape != y.shape
        or w.ndim != 2
        or w.shape != g.shape
        or x.shape[-1] != w.size(1)
    ):
        return None
    width, depth = w.shape
    if depth < 16 or depth % 16 or width < 16 or not x.is_cuda:
        return None
    rows = x.numel() // depth
    total = rows * width
    if (
        not rows
        or max(x.numel(), w.numel(), total) >= 2**31
        or total * 2 > 128 * 1024**2
    ):
        return None
    if any(t.device != x.device for t in (y, w, g)):
        return None
    if mask is not None and (
        not mask.is_contiguous() or mask.numel() != rows or mask.device != x.device
    ):
        return None
    shared = x is y
    x = x.to(torch.bfloat16).contiguous()
    y = x if shared else y.to(torch.bfloat16).contiguous()
    w = w.to(torch.bfloat16).contiguous()
    g = g.to(torch.bfloat16).contiguous()
    page = 256
    pages = triton.cdiv(total, page)
    with torch_device_fn.device(x.device):
        flags = torch.empty((total,), device=x.device, dtype=torch.uint8)
        indices = torch.empty_like(flags)
        counts = torch.empty((pages,), device=x.device, dtype=torch.int32)
        out = x.new_empty((*x.shape[:-1], width))
        m = mask if mask is not None else x
        _project_gate[triton.cdiv(rows, 64), triton.cdiv(width, 64)](
            x,
            y,
            w,
            g,
            m,
            out,
            flags,
            rows,
            width,
            depth,
            shared,
            mask is not None,
            True,
            64,
            64,
            32,
            num_warps=4,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _compact[(pages,)](flags, indices, counts, total, page, num_warps=4)
        table, ready = constants(x.device)
        torch.cuda.current_stream(x.device).wait_event(ready)
        _fix[(pages,)](
            x,
            y,
            w,
            g,
            m,
            out,
            indices,
            counts,
            table,
            width,
            depth,
            shared,
            mask is not None,
            page,
            16,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out


@contextmanager
def install():
    mod = import_module("flag_gems.fused.protenix")
    prior = mod._PPU_GATE_EPILOGUE
    hits = Counter()

    def route(x, y, w, g, mask, fp32):
        candidate = fused(x, y, w, g, mask, fp32)
        if candidate is None:
            return prior(x, y, w, g, mask, fp32)
        hits[(w.size(1), w.size(0), x is y)] += 1
        return candidate

    with patch.object(mod, "_PPU_GATE_EPILOGUE", route):
        yield hits
