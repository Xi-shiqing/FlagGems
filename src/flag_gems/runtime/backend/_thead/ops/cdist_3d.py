"""Vectorized Euclidean distance and its two coordinate gradients on T-Head."""

import triton
import triton.language as tl

from flag_gems.utils import libentry, tl_extra_shim


def use_tiled_l2(p, points, refs, features, total_pairs):
    # Small point sets use the general kernel. These kernels use 32-bit offsets.
    return (p == 2.0 and features == 3 and min(points, refs) >= 128
            and 0 < total_pairs < 2**31 and total_pairs // (points * refs) <= 65535)


@libentry()
@triton.jit
def _distance(x, y, out, P: tl.constexpr, R: tl.constexpr, TILE: tl.constexpr):
    pair = tl.program_id(0) * TILE + tl.arange(0, TILE)
    batch = tl.program_id(1)
    valid = pair < P * R
    left = x + (batch * P + pair // R) * 3
    right = y + (batch * R + pair % R) * 3
    dx = tl.load(left, valid, 0.0).to(tl.float32) - tl.load(right, valid, 0.0).to(tl.float32)
    dy = tl.load(left + 1, valid, 0.0).to(tl.float32) - tl.load(right + 1, valid, 0.0).to(tl.float32)
    dz = tl.load(left + 2, valid, 0.0).to(tl.float32) - tl.load(right + 2, valid, 0.0).to(tl.float32)
    # The original length-four reduction combines lanes 0 and 2 first.
    xz = tl_extra_shim.add_rn(tl_extra_shim.mul_rn(dx, dx), tl_extra_shim.mul_rn(dz, dz))
    norm = tl_extra_shim.add_rn(xz, tl_extra_shim.mul_rn(dy, dy))
    tl.store(out + batch * P * R + pair, tl_extra_shim.sqrt_rn(norm), valid)


@libentry()
@triton.jit
def _gradient(x, y, dist, grad, out, P: tl.constexpr, R: tl.constexpr,
              FIRST: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(1)
    coord = tl.program_id(0) * TILE + tl.arange(0, TILE)
    point = coord // 3
    axis = coord % 3
    points: tl.constexpr = P if FIRST else R
    length: tl.constexpr = R if FIRST else P
    active = coord < points * 3
    if FIRST:
        centre = tl.load(x + batch * P * 3 + coord, active, 0.0).to(tl.float32)
    else:
        centre = tl.load(y + batch * R * 3 + coord, active, 0.0).to(tl.float32)

    lanes = tl.arange(0, 4)
    sums = tl.full((TILE, 4), 0.0, tl.float32)
    for step in range(tl.cdiv(length, 4)):
        ref = 4 * step + lanes
        valid = active[:, None] & (ref[None, :] < length)
        if FIRST:
            other_ptr = y + (batch * R + ref[None, :]) * 3 + axis[:, None]
            pair = (batch * P + point[:, None]) * R + ref[None, :]
        else:
            other_ptr = x + (batch * P + ref[None, :]) * 3 + axis[:, None]
            pair = (batch * P + ref[None, :]) * R + point[:, None]
        other = tl.load(other_ptr, valid, 0.0).to(tl.float32)
        d = tl.load(dist + pair, valid, 1.0).to(tl.float32)
        g = tl.load(grad + pair, valid, 0.0).to(tl.float32)
        term = tl_extra_shim.div_rn(tl_extra_shim.mul_rn(g, centre[:, None] - other), d)
        sums = tl_extra_shim.add_rn(sums, tl.where(valid & (d > 0.0), term, 0.0))
    # Preserve the scalar backend's four streams and final left-to-right sum.
    even, odd = tl.split(tl.reshape(sums, (TILE, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    total = tl_extra_shim.add_rn(tl_extra_shim.add_rn(tl_extra_shim.add_rn(a, b), c), d)
    tl.store(out + batch * points * 3 + coord, total, active)


def tiled_distance(x, y, out, points, refs):
    batches = out.numel() // (points * refs)
    tile = 128 if points * refs <= 65536 else 256
    _distance[(triton.cdiv(points * refs, tile), batches)](
        x, y, out, points, refs, tile, num_warps=4, num_stages=1, enable_fp_fusion=False
    )


def tiled_gradient(x, y, dist, grad, out, first):
    points, refs = x.shape[-2], y.shape[-2]
    batches = dist.numel() // (points * refs)
    if first:
        size, tile, warps = points, 4, 1 if refs >= 512 else 4
    else:
        size, tile, warps = refs, 32 if points >= 512 else 8, 4
    _gradient[(triton.cdiv(size * 3, tile), batches)](
        x, y, dist, grad, out, points, refs, first, tile,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
