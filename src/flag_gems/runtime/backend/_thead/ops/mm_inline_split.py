import torch
import triton

from flag_gems.ops.tf32_precision import tf32_enabled_for_active_module
from flag_gems.runtime import torch_device_fn


def ieee_narrow_tiles(m, n, k, ak, bn):
    if ak != 1:
        return None
    if k == 256 and n == 16 and 56_000 <= m <= 65_536:
        return (64 if bn == 1 else 128, 16)
    if k == 16 and n in (4, 16) and 225_000 <= m <= 327_680:
        return (64 if bn == 1 else 128, 16)
    return None


def try_inline_split(a, b, out, m, n, k, parts, kernel):
    """Finish short ordered split-K products in registers on the PPU."""
    narrow = (
        (k == 256 and n == 16 and 56_000 <= m <= 65_536)
        or (k == 16 and n in (4, 16) and 225_000 <= m <= 327_680)
        or (k == 128 and n == 16 and 2560 <= m <= 10_240)
    )
    square = k == n == 128 and 128 <= m <= 8192
    tall = 12_000 <= m <= 13_000 and (k, n) in (
        (3, 128),
        (128, 128),
        (128, 256),
        (256, 128),
    )
    wide = n == 384 and (
        (k == 768 and 192 <= m <= 1225) or (m == 768 and 960 <= k <= 1024)
    )
    if not (narrow or square or tall or wide):
        return None
    tf32 = tf32_enabled_for_active_module()
    if not tf32 and not narrow:
        return None

    # The public out variant can share storage with an input. Its two-launch
    # implementation finishes reading both inputs before writing any output.
    am, ak = a.stride()
    bk, bn = b.stride()
    if (
        not a.is_cuda
        or a.dtype != torch.float32
        or b.dtype != a.dtype
        or out.dtype != a.dtype
        or b.device != a.device
        or out.device != a.device
        or out.shape != (m, n)
        or not out.is_contiguous()
        or (am, ak) not in ((k, 1), (1, m))
        or (bk, bn) not in ((n, 1), (1, k))
        or a.is_neg()
        or b.is_neg()
        or out.is_neg()
        or torch._C._overlaps(a, out)
        or torch._C._overlaps(b, out)
    ):
        return None

    if not tf32:
        block = ieee_narrow_tiles(m, n, k, ak, bn)
        if block is None:
            return None
    elif narrow:
        if ak != 1:
            return None
        bm = 64 if k == 256 and bn != 1 else 128
        block = (bm, 16)
    elif square:
        block = (64, 64) if m > 512 else (32, 64)
    elif tall:
        if ak != 1:
            return None
        block = (64, 128) if bn == 1 else (64, 64)
    elif k == 768:
        if bn != 1 and m > 512:
            return None
        block = (64, 128) if m > 512 else (32, 64)
    else:
        block = (64, 64)

    bm, bn_tile = block
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn_tile),)
    with torch_device_fn.device(a.device):
        # Both kernels split at ceil(k / parts), add each 32-wide dot in
        # order, then add the partial sums in ascending split order. Bounds
        # above keep even masked tile offsets within signed 32-bit range.
        kernel[grid](
            a,
            b,
            out,
            m,
            n,
            k,
            am,
            ak,
            bk,
            bn,
            *out.stride(),
            SPLIT_K=parts,
            BLOCK_M=bm,
            BLOCK_N=bn_tile,
            BLOCK_K=32,
            ALLOW_TF32=tf32,
            B_RNE_PREPACKED=False,
            INDEX_64=False,
            num_warps=4,
            num_stages=2,
        )
    return out
