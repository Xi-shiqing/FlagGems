"""Compute both BF16 dot-product carries for a flagged output.
One range check covers both factors. Wide fallback has separate register usage.
An idle lane duplicates a valid row and never commits its result.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.runtime import torch_device_fn

from .group_rz13 import _aligned
from .row_shift13 import regular
from .signed_gate_sfu import _sigmoid, constants
from .vetted_group13 import check_range
from .wide_page13 import _project_gate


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
    normal: tl.constexpr,
    binary: tl.constexpr,
    unroll: tl.constexpr,
):
    if (tl.load(BAD) == 0) != normal:
        return
    tl.static_assert(depth % 16 == 0 and depth % (16 * unroll) == 0)
    # Treat each word as a sorted set of up to 32 indices. Find the word
    # containing each requested rank, then descend its five bit partitions.
    begin = tl.program_id(0) * page
    word = tl.arange(0, page // 32)
    packed = tl.load(BITS + begin // 32 + word, begin + 32 * word < rows * width, 0)
    pop = libdevice.popc(packed).to(tl.int32)
    count = tl.sum(pop, 0)
    if count > 0:
        end = tl.cumsum(pop, 0)
        lane = tl.arange(0, block)
        for wave in range(tl.cdiv(count, block)):
            q = wave * block + lane
            loc = tl.minimum(q, count - 1)
            if binary:
                tl.static_assert(page == 4096)
                column = tl.full((block,), 0, tl.int32)
                for level in tl.static_range(6, -1, -1):
                    candidate = column + (1 << level)
                    col_end = tl.gather(end, candidate - 1, 0)
                    column = tl.where(col_end <= loc, candidate, column)
            else:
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
            for chunk in range(depth // (16 * unroll)):
                for j in tl.static_range(0, unroll):
                    k = (chunk * unroll + j) * 16 + tl.arange(0, 16)
                    ix = r[:, None] * depth + k[None, :]
                    iw = c[:, None] * depth + k[None, :]
                    left = tl.load(x + ix)
                    right = left if shared else tl.load(y + ix)
                    weight = tl.load(w + iw)
                    wg = tl.load(v + iw)
                    if normal:
                        value = regular(value, left, weight)
                        gate = regular(gate, right, wg)
                    else:
                        value = _aligned(value, left, weight)
                        gate = _aligned(gate, right, wg)
            result = value * _sigmoid(gate, TABLE)
            if masked:
                result *= tl.load(mask + r, live, 0.0).to(tl.bfloat16).to(tl.float32)
            tl.store(out + idx, result.to(tl.bfloat16), live)


def fused(x, y, w, g, mask, fp32, page=4096, lanes=16, binary=False, unroll=1):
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
        for fast in (True, False):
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
                fast,
                binary if fast else False,
                unroll if fast and depth % (16 * unroll) == 0 else 1,
                num_warps=1,
                num_stages=1,
                enable_fp_fusion=False,
            )
    return out
