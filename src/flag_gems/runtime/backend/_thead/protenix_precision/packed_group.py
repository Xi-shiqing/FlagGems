"""Align BF16 products using integer significands and a shared binary exponent."""

import triton
import triton.language as tl

from .bf_operand_scale_group import _group


@triton.jit
def _aligned(head, x, y):
    xb = x.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    yb = y.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
    hb = head.to(tl.int32, bitcast=True)
    xe = (xb >> 7) & 255
    ye = (yb >> 7) & 255
    he = (hb >> 23) & 255
    exceptional = (
        (xe == 255)
        | (ye == 255)
        | ((xe == 0) & ((xb & 127) != 0))
        | ((ye == 0) & ((yb & 127) != 0))
    )
    special_head = (he == 255) | ((he == 0) & ((hb & 8388607) != 0))
    if (
        tl.sum(tl.sum(exceptional.to(tl.int32), 1), 0)
        + tl.sum(special_head.to(tl.int32), 0)
    ) > 0:
        result = _group(head, x, y)
    else:
        ex = xe + ye
        active = (xe != 0) & (ye != 0)
        unit = tl.maximum(
            tl.max(tl.where(active, ex - 279, -512), 1),
            tl.where(he != 0, he - 152, -512),
        )
        shift = ex - 268 - unit[:, None]
        product = ((xb & 127) | 128) * ((yb & 127) | 128)
        term = tl.where(
            shift >= 0,
            product << tl.minimum(11, tl.maximum(0, shift)),
            product >> tl.minimum(31, tl.maximum(0, -shift)),
        )
        signed = tl.where(((xb ^ yb) & 32768) != 0, -term, term)
        acc = tl.sum(tl.where(active, signed, 0), 1).to(tl.int64)
        hs = he - 150 - unit
        hm = (hb & 8388607) | 8388608
        hh = tl.where(
            hs >= 0,
            hm << tl.minimum(2, tl.maximum(0, hs)),
            hm >> tl.minimum(31, tl.maximum(0, -hs)),
        )
        acc += tl.where(he != 0, tl.where(hb < 0, -hh, hh), 0).to(tl.int64)
        scale = ((unit + 1023).to(tl.uint64) << 52).to(tl.float64, bitcast=True)
        exact = acc.to(tl.float64) * scale
        rn = exact.to(tl.float32)
        result = (
            rn.to(tl.uint32, bitcast=True)
            - (tl.abs(rn.to(tl.float64)) > tl.abs(exact)).to(tl.uint32)
        ).to(tl.float32, bitcast=True)
    return result


@triton.jit
def _compact(flags, indices, counts, total: tl.constexpr, page: tl.constexpr):
    pg = tl.program_id(0)
    lane = tl.arange(0, page)
    idx = pg * page + lane
    on = tl.load(flags + idx, idx < total, 0).to(tl.int32)
    pos = tl.cumsum(on, axis=0) - 1
    tl.store(indices + pg * page + pos, lane.to(tl.uint8), on != 0)
    tl.store(counts + pg, tl.sum(on, 0))
