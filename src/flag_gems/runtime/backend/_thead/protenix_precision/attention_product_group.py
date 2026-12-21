"""Accumulate eight already-rounded TF32 products with exact FP32 power-of-two scaling."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from .tf32_operand_exponents import _group as full_range


@triton.jit
def _group(head, x, y):
    # The two significands total at most 22 bits, so their product fits exactly in FP32.
    x = x.to(tl.float32)
    y = y.to(tl.float32)
    xb = tl.abs(x).to(tl.int32, bitcast=True)
    yb = tl.abs(y).to(tl.int32, bitcast=True)
    hb = tl.abs(head).to(tl.int32, bitcast=True)
    xe = xb >> 23
    ye = yb >> 23
    he = hb >> 23
    nonzero = (xe != 0) & (ye != 0)
    unit = tl.maximum(
        tl.max(tl.where(nonzero, xe + ye - 279, -512), 1),
        tl.where(he != 0, he - 152, -512),
    )
    unit = tl.where(unit == -512, 0, unit)
    irregular = (
        (xe == 255) | (ye == 255) | ((xe == 0) & (xb != 0)) | ((ye == 0) & (yb != 0))
    )
    use_wide = (
        (unit < -96)
        | (unit > 96)
        | (he == 255)
        | ((he == 0) & (hb != 0))
        | (tl.max(irregular.to(tl.int32), 1) != 0)
    )
    if tl.max(use_wide.to(tl.int32), 0) != 0:
        result = full_range(head, x, y)
    else:
        scale = ((127 - unit) << 23).to(tl.float32, bitcast=True)
        terms = ((x * y) * scale[:, None]).to(tl.int32)
        acc = tl.sum(terms, 1) + (head * scale).to(tl.int32)
        mag = tl.abs(acc).to(tl.uint32)
        high = 31 - libdevice.clz(tl.maximum(mag, 1).to(tl.int32, bitcast=True)).to(
            tl.int32
        )
        sig = (mag >> tl.maximum(high - 23, 0)) << tl.maximum(23 - high, 0)
        bits = (((unit + high + 127).to(tl.uint32) << 23) | (sig & 8388607)) | (
            (acc < 0).to(tl.uint32) << 31
        )
        result = tl.where(mag != 0, bits, 0).to(tl.float32, bitcast=True)
    return result
