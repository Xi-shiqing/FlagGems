"""Sixteen BF16 products aligned on a binary grid using exact FP32 power-of-two scaling."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .packed_group_bits import _aligned as integer_group


@triton.jit
def _aligned(head, x, y):
    tl.static_assert(x.shape[1] == 16)
    x = x.to(tl.float32)
    y = y.to(tl.float32)
    xb = tl.abs(x).to(tl.int32, bitcast=True)
    yb = tl.abs(y).to(tl.int32, bitcast=True)
    hb = tl.abs(head).to(tl.int32, bitcast=True)
    xe = xb >> 23
    ye = yb >> 23
    he = hb >> 23
    active = (xe != 0) & (ye != 0)
    unit = tl.maximum(
        tl.max(tl.where(active, xe + ye - 279, -512), 1),
        tl.where(he != 0, he - 152, -512),
    )
    unit = tl.where(unit == -512, 0, unit)
    special = (
        (xe == 255) | (ye == 255) | ((xe == 0) & (xb != 0)) | ((ye == 0) & (yb != 0))
    )
    bad = (
        (unit < -120)
        | (unit > 96)
        | (he == 255)
        | ((he == 0) & (hb != 0))
        | (tl.max(special.to(tl.int32), 1) != 0)
    )
    if tl.max(bad.to(tl.int32), 0) != 0:
        result = integer_group(head, x, y)
    else:
        scale = ((127 - unit) << 23).to(tl.float32, bitcast=True)
        terms = ((x * y) * scale[:, None]).to(tl.int32)
        carried = (head * scale).to(tl.int32)
        block = tl.sum(terms, 1)
        summed = block.to(tl.uint32) + carried.to(tl.uint32)
        sign = summed.to(tl.int32, bitcast=True) < 0
        overflow = ((block < 0) == (carried < 0)) & ((block < 0) != sign)
        neg = sign ^ overflow
        magnitude = tl.where(neg, 0 - summed, summed).to(tl.uint32)
        # Up to 16 terms. Each BF16 product on this grid is at most
        # 255**2 * 2**11. Their sum fits int32. The carry (< 2**26)
        # can flip the sign, so use the corrected sign and uint32 magnitude.
        value = libdevice.uint2float_rz(magnitude)
        result = tl.where(neg, -value, value) * ((127 + unit) << 23).to(
            tl.float32, bitcast=True
        )
    return result
