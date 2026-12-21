"""BF16 groups for normal operands in [2**-42,2**42) or zero.

Validate each operand buffer once on the device. For this range every product
is an integer multiple of 2**-98. The carry is also a multiple of that unit,
so clamping the grid below 2**-109 never changes it. With either operand zero
the biased exponent sum is at most 168 and cannot enlarge that grid.
"""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def check_range(X, BAD, COUNT: tl.constexpr, TILE: tl.constexpr):
    pos = tl.program_id(0) * TILE + tl.arange(0, TILE)
    x = tl.load(X + pos, pos < COUNT, 0.0)
    mag = x.to(tl.uint16, bitcast=True).to(tl.int32) & 32767
    outside = ((mag < 85 * 128) & (mag != 0)) | (mag >= 169 * 128)
    if tl.max(outside.to(tl.int32), 0) != 0:
        tl.atomic_or(BAD, 1, sem="relaxed")


@triton.jit
def regular(head, x, y):
    tl.static_assert(x.shape[1] == 16)
    a = x.to(tl.float32)
    b = y.to(tl.float32)
    ae = tl.abs(a).to(tl.int32, bitcast=True) >> 23
    be = tl.abs(b).to(tl.int32, bitcast=True) >> 23
    he = tl.abs(head).to(tl.int32, bitcast=True) >> 23
    e = tl.maximum(tl.maximum(tl.max(ae + be, 1) - 279, he - 152), -109)
    scale = ((127 - e) << 23).to(tl.float32, bitcast=True)
    terms = ((a * b) * scale[:, None]).to(tl.int32)
    carried = (head * scale).to(tl.int32)
    block = tl.sum(terms, 1)
    summed = block.to(tl.uint32) + carried.to(tl.uint32)
    sign = summed.to(tl.int32, bitcast=True) < 0
    overflow = ((block < 0) == (carried < 0)) & ((block < 0) != sign)
    neg = sign ^ overflow
    magnitude = tl.where(neg, 0 - summed, summed).to(tl.uint32)
    value = libdevice.uint2float_rz(magnitude)
    return tl.where(neg, -value, value) * ((127 + e) << 23).to(tl.float32, bitcast=True)
