"""Align BF16 products using integer significands and a shared binary exponent."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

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
        magnitude = tl.abs(acc).to(tl.uint32)
        nonzero = tl.maximum(magnitude, 1)
        high = 31 - libdevice.clz(nonzero.to(tl.int32, bitcast=True)).to(tl.int32)
        exponent = unit + high
        right = tl.minimum(31, tl.maximum(0, high - 23)).to(tl.uint32)
        left = tl.minimum(31, tl.maximum(0, 23 - high)).to(tl.uint32)
        significand = (magnitude >> right) << left
        normal = ((exponent + 127).to(tl.uint32) << 23) | (significand & 0x7FFFFF)
        subshift = unit + 149
        sub = tl.where(
            subshift >= 0,
            magnitude << tl.maximum(0, tl.minimum(31, subshift)).to(tl.uint32),
            tl.where(
                subshift <= -32,
                0,
                magnitude >> tl.maximum(0, tl.minimum(31, -subshift)).to(tl.uint32),
            ),
        )
        bits = tl.where(
            exponent > 127, 0x7F7FFFFF, tl.where(exponent >= -126, normal, sub)
        ).to(tl.uint32)
        bits = tl.where(magnitude == 0, 0, bits) | ((acc < 0).to(tl.uint32) << 31)
        result = bits.to(tl.float32, bitcast=True)
    return result
