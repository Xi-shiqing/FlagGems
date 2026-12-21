"""Empirical 12:6 carry and product weighting, independently checked against full repair.

Use data-dependent BF16 rounding intervals for both gated matrix products."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim
from flag_gems.utils.triton_lang_extension import div_rn

from .group_rz13 import _aligned
from .signed_gate_sfu import _sigmoid, constants
from .vetted_group13 import check_range, regular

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
        value_radius += 2.0 * tl.abs(value) + tl.dot(tl.abs(left), tl.trans(tl.abs(p)))
        gate_radius += 2.0 * tl.abs(gate) + tl.dot(tl.abs(right), tl.trans(tl.abs(g)))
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
    tl.static_assert(bk == 32)
    u = 1.1920928955078125e-7 * 6 * 1.001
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
    tl.static_assert(cn % 32 == 0 and width % 32 == 0)
    lane = tl.arange(0, 32)
    packed = tl.sum(
        tl.reshape(selected, (rm, cn // 32, 32)).to(tl.uint32) << lane[None, None, :], 2
    )
    word = tl.program_id(1) * (cn // 32) + tl.arange(0, cn // 32)
    tl.store(
        flags + r[:, None] * (width // 32) + word[None, :],
        packed,
        (r[:, None] < rows) & (word[None, :] < width // 32),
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
    BITS,
    TABLE,
    BAD,
    rows: tl.constexpr,
    width: tl.constexpr,
    depth: tl.constexpr,
    shared: tl.constexpr,
    masked: tl.constexpr,
    page: tl.constexpr,
    block: tl.constexpr,
):
    # Treat each word as a sorted set of up to 32 indices. Find the word
    # containing each requested rank, then descend its five bit partitions.
    begin = tl.program_id(0) * page
    word = tl.arange(0, page // 32)
    packed = tl.load(BITS + begin // 32 + word, begin + 32 * word < rows * width, 0)
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        fallback = tl.load(BAD) != 0
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, block)
        for wave in range(tl.cdiv(count, block)):
            q = wave * block + lane
            loc = tl.minimum(q, count - 1)
            column = tl.sum((end[None, :] <= loc[:, None]).to(tl.int32), 1)
            rank = loc - tl.gather(end - pop, column, 0)
            b = tl.gather(packed, column, 0).to(tl.uint32)
            bit = tl.full((block,), 0, tl.int32)
            for shift in tl.static_range(4, -1, -1):
                n = 1 << shift
                low = b & ((1 << n) - 1)
                amount = libdevice.popc(low.to(tl.int32)).to(tl.int32)
                skip = rank >= amount
                bit += tl.where(skip, n, 0)
                b = tl.where(skip, b >> n, low).to(tl.uint32)
                rank -= tl.where(skip, amount, 0)
            idx = begin + column * 32 + bit
            live = q < count
            r = idx // width
            c = idx % width
            value = tl.full((block,), 0.0, tl.float32)
            gate = tl.full((block,), 0.0, tl.float32)
            if fallback:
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
            else:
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
                    value = regular(value, left, weight)
                    gate = regular(gate, right, wg)
            result = value * _sigmoid(gate, TABLE)
            if masked:
                result *= tl.load(mask + r, live, 0.0).to(tl.bfloat16).to(tl.float32)
            tl.store(out + idx, result.to(tl.bfloat16), live)


def fused(x, y, w, g, mask, fp32, page=1024, lanes=16):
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
        or width % 32
        or total // 8 > 128 * 1024**2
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
    assert page in (512, 1024, 2048, 4096) and lanes in (8, 16, 32)
    pages = triton.cdiv(total, page)
    with torch_device_fn.device(x.device):
        # One word represents 32 output elements. No byte arrays or prefix buffers.
        flags = torch.empty((rows, width // 32), device=x.device, dtype=torch.int32)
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
        table, ready = constants(x.device)
        torch.cuda.current_stream(x.device).wait_event(ready)
        bad = torch.zeros(1, device=x.device, dtype=torch.int32)
        for op in ((x, w, g) if shared else (x, y, w, g)):
            check_range[(triton.cdiv(op.numel(), 4096),)](
                op, bad, op.numel(), 4096, num_warps=4
            )
        _fix[(pages,)](
            x,
            y,
            w,
            g,
            m,
            out,
            flags,
            table,
            bad,
            rows,
            width,
            depth,
            shared,
            mask is not None,
            page,
            lanes,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return out
