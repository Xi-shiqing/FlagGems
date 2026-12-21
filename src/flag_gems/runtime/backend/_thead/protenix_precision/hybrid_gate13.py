"""Use data-dependent BF16 rounding intervals for both gated matrix products."""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import tl_extra_shim

from .group_rz13 import _aligned
from .packed_group import _compact
from .residual_gate13 import _project_gate
from .signed_gate_sfu import _sigmoid, constants
from .vetted_group13 import check_range, regular

exp2 = tl_extra_shim.exp2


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
    BAD,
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
    fallback = tl.load(BAD) != 0
    for base in range(tl.cdiv(count, block)):
        pos = base * block + lanes
        live = pos < count
        idx = pg * page + tl.load(indices + pg * page + pos, live, 0).to(tl.int32)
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
        from .tile_gate13 import _fix as standard

        if total * depth < 128 * 1024**2:
            standard[(pages,)](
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
        else:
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
                indices,
                counts,
                table,
                bad,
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
