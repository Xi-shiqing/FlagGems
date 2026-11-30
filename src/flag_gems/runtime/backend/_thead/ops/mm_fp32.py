from flag_gems.ops.mm_gemv import mm_gemv
from flag_gems.ops.rank_one import rank_one
import logging
import os
from collections import OrderedDict
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mm_streamk import streamk_mm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import native_output_allocation as _native_output
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.device_info import get_device_capability, get_sm_count
from flag_gems.ops.tf32_precision import (
    capture_real_operands,
    empty_full_write,
    round_tf32_rne,
    tf32_enabled_for_active_module,
)

from .mm_inline_split import try_inline_split
from .mm_long_ieee import try_long_ieee_mm
from .mm_tf32_weight import try_weight_tf32

CACHE_USAGE_THRESHOLD = 0.8

logger = logging.getLogger(__name__)
_GENERAL_WIDE_ENABLED = os.environ.get("FLAG_GEMS_PPU_WIDE_GENERAL_MM", "1") != "0"


@lru_cache(maxsize=32)
def _general_device_sms(device):
    # Resource information belongs to the operand's device, not the first
    # device queried elsewhere in this process. Cache metadata only.
    with torch_device_fn.device(device):
        properties = torch_device_fn.get_device_properties(
            torch_device_fn.current_device()
        )
    return int(
        getattr(properties, "multi_processor_count", None)
        or getattr(properties, "multiProcessorCount", 0)
    )


@lru_cache(maxsize=512)
def _general_wide_plan(m, n, k, sms):
    if sms <= 0 or m < 64 or n < 128 or k < 64:
        return False
    blocks = triton.cdiv(m, 64) * triton.cdiv(n, 128)
    # A wide output block reduces available parallel work. Fill at least one
    # device wave and avoid a wave with more than one quarter idle slots.
    return blocks >= sms and 4 * blocks >= 3 * triton.cdiv(blocks, sms) * sms


def _general_config(configs, named_args, **kwargs):
    wide = {**named_args, **kwargs}.get("WIDE", False)
    return [config for config in configs if (config.kwargs["BLOCK_M"] == 64) == wide]


def _allow_tf32():
    """Read the global TF32 switch and the per-module restore mask."""
    return tf32_enabled_for_active_module()


@triton.jit
def prev_multiple_of(a, b):
    # the largest x<a that x%b ==0
    return tl.cdiv(a, b) * b - b


@libentry()
@libtuner(
    configs=[triton.Config(
        {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32},
        num_warps=4, num_stages=1,
    ), triton.Config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32},
        num_warps=4, num_stages=1,
    )],
    # Add 'stride_am' and 'stride_bk' to trigger autotune for tensors with the same shape but different strides.
    key=["M", "N", "K", "stride_am", "stride_bk", "WIDE"],
    strategy=["align32", "align32", "align32", "align32", "align32", "default"],
    prune_configs_by={"early_config_prune": _general_config},
    warmup=5,
    rep=10,
)
@triton.jit
def mm_kernel_general(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
    WIDE: tl.constexpr = False,
):
    # matrix multiplication
    pid = tle.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    # do matrix multiplication
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    prev_multiple = prev_multiple_of(K, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, prev_multiple, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        a = tl.load(A + (ram[:, None] * stride_am + rk[None, :] * stride_ak))
        b = tl.load(B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn))
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        acc += tl.dot(
            round_tf32_rne(a, ALLOW_TF32),
            round_tf32_rne(b, ALLOW_TF32),
            out_dtype=tl.float32,
            allow_tf32=ALLOW_TF32,
        )

    # loop peeling
    rk = (prev_multiple + tl.arange(0, BLOCK_K)).to(tl.int64)
    mask_k = rk < K
    a = tl.load(
        A + (ram[:, None] * stride_am + rk[None, :] * stride_ak),
        mask=mask_k[None, :],
        other=0.0,
    )
    b = tl.load(
        B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn),
        mask=mask_k[:, None],
        other=0.0,
    )
    if a.dtype != b.dtype:
        a = a.to(C.dtype.element_ty)
        b = b.to(C.dtype.element_ty)
    acc += tl.dot(
        round_tf32_rne(a, ALLOW_TF32),
        round_tf32_rne(b, ALLOW_TF32),
        out_dtype=tl.float32,
        allow_tf32=ALLOW_TF32,
    )

    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    # handles write-back with reduction-splitting
    tl.store(C, acc, mask=mask)


@libentry()
@triton.jit
def mm_kernel_h100_fp32_splitk(
    A, B, partials, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    """Deterministic FP32 split-K GEMM used for the PPU/H100 protocol."""
    pid = tle.program_id(0)
    split_id = tle.program_id(1)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    chunk_k = tl.cdiv(K, SPLIT_K)
    split_start = split_id * chunk_k
    split_end = tl.minimum(split_start + chunk_k, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for offset_k in range(0, chunk_k, BLOCK_K):
        rk = split_start + offset_k + tl.arange(0, BLOCK_K)
        mask_k = rk < split_end
        a = tl.load(
            A + rm[:, None] * stride_am + rk[None, :] * stride_ak,
            mask=(rm < M)[:, None] & mask_k[None, :], other=0.0,
        )
        b = tl.load(
            B + rk[:, None] * stride_bk + rn[None, :] * stride_bn,
            mask=mask_k[:, None] & (rn < N)[None, :], other=0.0,
        )
        acc += tl.dot(
            round_tf32_rne(a, ALLOW_TF32),
            round_tf32_rne(b, ALLOW_TF32),
            out_dtype=tl.float32,
            allow_tf32=ALLOW_TF32,
        )
    offset = (split_id * M + rm)[:, None] * N + rn[None, :]
    tl.store(
        partials + offset,
        acc,
        mask=(rm < M)[:, None] & (rn < N)[None, :],
    )


@libentry()
@triton.jit
def mm_kernel_h100_fp32_splitk_reduce(
    partials, C, elements, stride_cm, stride_cn, N,
    split_k, BLOCK: tl.constexpr,
):
    offsets = tle.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < elements
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split_id in range(0, split_k):
        acc += tl.load(
            partials + split_id * elements + offsets,
            mask=mask,
            other=0.0,
        )
    rows = offsets // N
    cols = offsets % N
    tl.store(C + rows * stride_cm + cols * stride_cn, acc, mask=mask)


def _ppu_h100_splitk_parts(M, N, K):
    # Shape-aware deterministic schedules selected from the H100 FP32 probe.
    # This is still a pure FlagGems kernel; no PPU-native fallback is involved.
    if K > 8192 or N > 512:
        return None
    if M <= 8:
        return 2
    if M <= 512:
        if K > 4096:
            return 32
        if K <= 256:
            return 2 if N <= 128 else 3
        return 8
    if K <= 256 and N >= 256:
        return 2
    return 3


def ppu_h100_fp32_splitk_scenario(a, b, M, N, K):
    return (
        os.environ.get("FLAG_GEMS_PPU_H100_SPLITK", "1") == "1"
        and os.path.isdir("/usr/local/PPU_SDK")
        and a.dtype is torch.float32
        and b.dtype is torch.float32
        and M > 0 and N > 0 and K > 0
        and _ppu_h100_splitk_parts(M, N, K) is not None
    )


def ppu_h100_fp32_splitk_mm(a, b, c, M, N, K):
    split_k = _ppu_h100_splitk_parts(M, N, K)
    assert split_k is not None
    direct = try_inline_split(a, b, c, M, N, K, split_k, mm_direct_fused)
    if direct is not None:
        return direct
    block = 64
    partials = _native_output.empty_for_overwrite(
        (split_k, M, N), device=a.device, dtype=torch.float32
    )
    grid = (triton.cdiv(M, block) * triton.cdiv(N, block), split_k)
    with torch_device_fn.device(a.device):
        mm_kernel_h100_fp32_splitk[grid](
            a, b, partials, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            SPLIT_K=split_k, BLOCK_M=block, BLOCK_N=block, BLOCK_K=32,
            ALLOW_TF32=_allow_tf32(),
            num_warps=4, num_stages=2,
        )
        mm_kernel_h100_fp32_splitk_reduce[(triton.cdiv(M * N, 256),)](
            partials, c, M * N, c.stride(0), c.stride(1), N,
            split_k, BLOCK=256, num_warps=4,
        )
    return c


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


def general_mm(a, b, c, M, N, K):
    result = try_long_ieee_mm(a, b, c, M, N, K)
    if result is not None:
        return result
    logger.debug(
        "GEMS MM, [mm scenario]: general, [shape info]: [-, %s, %s, %s](batch, M, N, K), "
        "[A column-major]: %s, [B column-major]: %s",
        M,
        N,
        K,
        a.stride(0) == 1,
        b.stride(0) == 1,
    )
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        allow_tf32 = _allow_tf32()
        if allow_tf32 and M == 1225:
            result = try_weight_tf32(a, b, c, M, N, K)
            if result is not None:
                return result
        # Complete-model timing favors retaining the existing TF32 tiles.
        # Amortize wider FP32 blocks only with enough parallel work.
        wide = (
            _GENERAL_WIDE_ENABLED
            and not allow_tf32
            and _general_wide_plan(M, N, K, _general_device_sms(a.device))
            and a.dtype == b.dtype == c.dtype == torch.float32
            and not torch._C._overlaps(c, a)
            and not torch._C._overlaps(c, b)
        )
        mm_kernel_general[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            GROUP_M=8,
            ALLOW_TF32=allow_tf32,
            WIDE=wide,
        )
    return c


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_self_transpose"),
    key=["M", "K", "stride_am", "stride_ak"],
    strategy=["align32", "align32", "align32", "align32"],
    warmup=2,
    rep=4,
)
@triton.jit
def mm_kernel_syrk(
    A,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ALLOW_TF32: tl.constexpr,
):
    pid = tl.program_id(0)

    # Packed lower-triangular launch domain:
    #   pid = row * (row + 1) / 2 + col, where 0 <= col <= row.
    #
    # Invert the triangular-number indexing by solving:
    #   row^2 + row - 2 * pid = 0
    # => row = (-1 + sqrt(1 + 8 * pid)) / 2
    #
    # We take floor(...) as the candidate row, then apply an integer +/-1 correction
    # because fp32 sqrt can be off near triangular-number boundaries.
    pid_f = pid.to(tl.float32)
    pid_m = tl.floor((tl.sqrt(8.0 * pid_f + 1.0) - 1.0) / 2.0).to(tl.int32)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_m = tl.where(tri_start > pid, pid_m - 1, pid_m)
    next_tri_start = (pid_m + 1) * (pid_m + 2) // 2
    pid_m = tl.where(next_tri_start <= pid, pid_m + 1, pid_m)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_n = pid - tri_start

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_M + tl.arange(0, BLOCK_M)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(tl.int64)
    ran = tl.max_contiguous(tl.multiple_of(rn % M, BLOCK_M), BLOCK_M).to(tl.int64)
    rm = rm.to(tl.int64)
    rn = rn.to(tl.int64)
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int64)
        mask_k = rk < K
        a = tl.load(
            A + (ram[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            A + (rk[:, None] * stride_ak + ran[None, :] * stride_am),
            mask=mask_k[:, None],
            other=0.0,
        )
        acc += tl.dot(
            round_tf32_rne(a, ALLOW_TF32),
            round_tf32_rne(b, ALLOW_TF32),
            out_dtype=tl.float32,
            allow_tf32=ALLOW_TF32,
        )

    out = acc.to(C.dtype.element_ty)
    c_ptr = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < M)[None, :]
    tl.store(c_ptr, out, mask=mask)

    if pid_m > pid_n:
        c_t_ptr = C + (rn[:, None] * stride_cm + rm[None, :] * stride_cn)
        mask_t = (rn < M)[:, None] & (rm < M)[None, :]
        tl.store(c_t_ptr, tl.trans(out), mask=mask_t)


def is_syrk_transpose_pair(a, b):
    return (
        a.ndim == 2
        and b.ndim == 2
        and a.shape[0] == b.shape[1]
        and a.shape[1] == b.shape[0]
        and a.stride(0) == b.stride(1)
        and a.stride(1) == b.stride(0)
        and a.storage_offset() == b.storage_offset()
        and a.data_ptr() == b.data_ptr()
    )


def syrk_mm(a, c, M, K):
    grid = lambda META: (
        # Number of tile rows is tiles = ceil(M / BLOCK_M).
        # Packed lower triangle contains:
        #   1 + 2 + ... + tiles = tiles * (tiles + 1) / 2
        triton.cdiv(M, META["BLOCK_M"])
        * (triton.cdiv(M, META["BLOCK_M"]) + 1)
        // 2,
    )
    with torch_device_fn.device(a.device):
        mm_kernel_syrk[grid](
            a,
            c,
            M,
            K,
            a.stride(0),
            a.stride(1),
            c.stride(0),
            c.stride(1),
            ALLOW_TF32=_allow_tf32(),
        )
    return c


def streamk_scenario(a, b, M, N, K):
    # TODO: this my change sometime according to the realbenchmark result
    # Currently, the best configuration for streamk has only been tested on A100(capability[0] == 8).
    # The optimal settings for other devices need to be determined through real testing.
    capability = get_device_capability()
    return (
        capability[0] == 8
        and a.dtype in [torch.float16, torch.bfloat16]
        and b.dtype in [torch.float16, torch.bfloat16]
        and a.is_contiguous()
        and b.is_contiguous()
        and K > M * 5
        and K > N * 5
    )


@triton.jit
def mm_rne_pack_rhs(B, BR, K, N, stride_bk, stride_bn,
                    BLOCK: tl.constexpr):
    """Round each RHS value once, instead of once for every M tile."""
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    k = idx // N
    n = idx % N
    mask = idx < K * N
    value = tl.load(B + k * stride_bk + n * stride_bn, mask, other=0.0)
    value = round_tf32_rne(value, True)
    tl.store(BR + idx, value, mask)


@triton.jit
def mm_direct_fused(A, B, C, M, N, K,
                    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr,
                    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                    ALLOW_TF32: tl.constexpr,
                    B_RNE_PREPACKED: tl.constexpr,
                    INDEX_64: tl.constexpr = True):
    index_dtype: tl.constexpr = tl.int64 if INDEX_64 else tl.int32
    pid = tle.program_id(0).to(index_dtype)
    grid_n = tl.cdiv(N, BLOCK_N)
    rm = ((pid // grid_n) * BLOCK_M + tl.arange(0, BLOCK_M)).to(index_dtype)
    rn = ((pid % grid_n) * BLOCK_N + tl.arange(0, BLOCK_N)).to(index_dtype)
    chunk_k = tl.cdiv(K, SPLIT_K)
    result = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for split_id in range(0, SPLIT_K):
        split_start = split_id * chunk_k
        split_end = tl.minimum(split_start + chunk_k, K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for offset_k in range(0, chunk_k, BLOCK_K):
            rk = (split_start + offset_k + tl.arange(0, BLOCK_K)).to(index_dtype)
            mask_k = rk < split_end
            a = tl.load(A + rm[:, None] * stride_am + rk[None, :] * stride_ak,
                        mask=(rm < M)[:, None] & mask_k[None, :], other=0.0)
            b = tl.load(B + rk[:, None] * stride_bk + rn[None, :] * stride_bn,
                        mask=mask_k[:, None] & (rn < N)[None, :], other=0.0)
            a = round_tf32_rne(a, ALLOW_TF32)
            if not B_RNE_PREPACKED:
                b = round_tf32_rne(b, ALLOW_TF32)
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=ALLOW_TF32)
        if SPLIT_K == 1:
            result = acc
        else:
            result += acc
    tl.store(C + rm[:, None] * stride_cm + rn[None, :] * stride_cn,
             result, mask=(rm < M)[:, None] & (rn < N)[None, :])


# PPU inference: copy the RHS per call; never cache model weights.
_PPU_PACK_RHS_AVAILABLE = os.path.isdir("/usr/local/PPU_SDK")


def _should_pack_rhs(a, b):
    return (
        _PPU_PACK_RHS_AVAILABLE
        and not torch.is_grad_enabled()
        and a.dtype is torch.float32 and b.dtype is torch.float32
        and a.shape[0] >= 16384
        and 64 <= a.shape[1] <= 1024
        and 64 <= b.shape[1] <= 1024
        and a.shape[0] * a.shape[1] * b.shape[1] >= 536870912
        and a.device.type == "cuda"
        and a.is_contiguous()
        and b.stride(0) == 1 and b.stride(1) == b.shape[0]
        and not _allow_tf32()
    )


def _maybe_pack_rhs(a, b):
    return b.contiguous() if _should_pack_rhs(a, b) else b



_DIRECT_ENABLED = True


def _should_direct(a, b):
    return (
        _DIRECT_ENABLED and _PPU_PACK_RHS_AVAILABLE
        and not torch.is_grad_enabled()
        and a.dtype is torch.float32 and b.dtype is torch.float32
        and a.device.type == "cuda"
        and a.shape[0] > 0
        and 64 <= a.shape[1] <= 1024
        and 128 <= b.shape[1] <= 1024
        and ((b.shape[1] <= 512 and a.shape[1] <= 512
              and (a.shape[1] <= 256 or a.shape[0] >= 4096))
             or (b.shape[1] > 512 and a.shape[0] >= 4096))
        and a.is_contiguous()
        and b.stride(0) == 1 and b.stride(1) == b.shape[0]
        and os.environ.get("FLAG_GEMS_PPU_H100_SPLITK", "1") == "1"
        # Keep the TF32 direct route experimental and opt-in; strict FP32 remains default.
        and (not _allow_tf32() or os.environ.get("FLAG_GEMS_PPU_DIRECT_TF32", "0") == "1")
    )


def _direct_pack_profitable(a, b):
    # Small launches prefer no copy; wide/large products amortize the conversion.
    return a.shape[0] >= 131072 or ((a.shape[1] >= 256 or b.shape[1] > 512) and a.shape[0] >= 16384)


def _tf32_rne_rhs_prepack_enabled():
    return (
        _allow_tf32()
        and os.environ.get("FLAG_GEMS_PPU_TF32_RNE_PACK_RHS", "0") == "1"
    )


_TF32_RNE_RHS_CACHE = OrderedDict()
_TF32_RNE_RHS_CACHE_BYTES = 0
_TF32_RNE_RHS_CACHE_SETTING = None
_TF32_RNE_RHS_CACHE_LIMIT_BYTES = 0
_TF32_RNE_RHS_CACHE_COUNTS = {
    "hits": 0,
    "misses": 0,
    "evictions": 0,
    "uncacheable": 0,
}


def _tf32_rne_rhs_cache_capacity():
    """Return the opt-in packed-RHS cache budget and enforce budget changes."""
    global _TF32_RNE_RHS_CACHE_SETTING
    global _TF32_RNE_RHS_CACHE_LIMIT_BYTES
    global _TF32_RNE_RHS_CACHE_BYTES
    setting = os.environ.get("FLAG_GEMS_PPU_TF32_RNE_RHS_CACHE_MB", "0")
    if setting != _TF32_RNE_RHS_CACHE_SETTING:
        _TF32_RNE_RHS_CACHE_SETTING = setting
        try:
            _TF32_RNE_RHS_CACHE_LIMIT_BYTES = max(0, int(float(setting) * 1024 * 1024))
        except ValueError:
            _TF32_RNE_RHS_CACHE_LIMIT_BYTES = 0
        while _TF32_RNE_RHS_CACHE_BYTES > _TF32_RNE_RHS_CACHE_LIMIT_BYTES:
            _, (_, _, size) = _TF32_RNE_RHS_CACHE.popitem(last=False)
            _TF32_RNE_RHS_CACHE_BYTES -= size
            _TF32_RNE_RHS_CACHE_COUNTS["evictions"] += 1
    return _TF32_RNE_RHS_CACHE_LIMIT_BYTES


def _tf32_rne_rhs_cache_stats(reset=False):
    """Expose counters for diagnostics; reset counters without clearing entries."""
    capacity = _tf32_rne_rhs_cache_capacity()
    result = {
        **_TF32_RNE_RHS_CACHE_COUNTS,
        "entries": len(_TF32_RNE_RHS_CACHE),
        "bytes": _TF32_RNE_RHS_CACHE_BYTES,
        "capacity_bytes": capacity,
    }
    if reset:
        for key in _TF32_RNE_RHS_CACHE_COUNTS:
            _TF32_RNE_RHS_CACHE_COUNTS[key] = 0
    return result


def _tf32_rne_rhs_cache_lookup(b):
    """Find a packed RHS by storage/version and current stream identity."""
    if _tf32_rne_rhs_cache_capacity() <= 0:
        return None, None
    try:
        version = int(b._version)
        stream = int(torch.cuda.current_stream(b.device).cuda_stream)
    except (RuntimeError, AttributeError):
        _TF32_RNE_RHS_CACHE_COUNTS["uncacheable"] += 1
        return None, None
    storage = b.untyped_storage()
    key = (
        int(storage.data_ptr()), int(storage.nbytes()), int(b.storage_offset()),
        tuple(int(x) for x in b.shape), tuple(int(x) for x in b.stride()),
        str(b.dtype), str(b.device), version, stream,
    )
    entry = _TF32_RNE_RHS_CACHE.get(key)
    if entry is None:
        _TF32_RNE_RHS_CACHE_COUNTS["misses"] += 1
        return key, None
    _TF32_RNE_RHS_CACHE.move_to_end(key)
    _TF32_RNE_RHS_CACHE_COUNTS["hits"] += 1
    return key, entry[1]


def _tf32_rne_rhs_cache_insert(key, rhs, packed):
    """Retain the source tensor to prevent storage-pointer reuse while cached."""
    global _TF32_RNE_RHS_CACHE_BYTES
    capacity = _tf32_rne_rhs_cache_capacity()
    if key is None or capacity <= 0:
        return
    size = int(packed.numel() * packed.element_size())
    if size > capacity:
        _TF32_RNE_RHS_CACHE_COUNTS["uncacheable"] += 1
        return
    old = _TF32_RNE_RHS_CACHE.pop(key, None)
    if old is not None:
        _TF32_RNE_RHS_CACHE_BYTES -= old[2]
    while _TF32_RNE_RHS_CACHE_BYTES + size > capacity:
        _, (_, _, evicted_size) = _TF32_RNE_RHS_CACHE.popitem(last=False)
        _TF32_RNE_RHS_CACHE_BYTES -= evicted_size
        _TF32_RNE_RHS_CACHE_COUNTS["evictions"] += 1
    _TF32_RNE_RHS_CACHE[key] = (rhs, packed, size)
    _TF32_RNE_RHS_CACHE_BYTES += size


def _direct_offsets_fit_i32(M, N, K, am, ak, bk, bn, cm, cn, split_k):
    # Include masked edge tiles; keep large/negative offsets on the original path.
    return (
        max(M + 64, N + 128, K + 32 + split_k) < 2**31
        and min(am, ak, bk, bn, cm, cn) >= 0
        and (M + 64) * am + (K + 32 + split_k) * ak < 2**31
        and (K + 32 + split_k) * bk + (N + 128) * bn < 2**31
        and (M + 64) * cm + (N + 128) * cn < 2**31
    )


def _direct_mm(a, b, c, M, N, K):
    # N>512 uses the original unsplit general-MM accumulation order.
    split_k = _ppu_h100_splitk_parts(M, N, K) or 1
    prepack_rhs = _tf32_rne_rhs_prepack_enabled()
    if prepack_rhs:
        cache_key, b_rne = _tf32_rne_rhs_cache_lookup(b)
        if b_rne is None:
            b_rne = _native_output.empty_for_overwrite((K, N), device=b.device, dtype=b.dtype)
            with torch_device_fn.device(a.device):
                mm_rne_pack_rhs[(triton.cdiv(K * N, 1024),)](
                    b, b_rne, K, N, b.stride(0), b.stride(1),
                    1024, num_warps=4, num_stages=1,
                )
            _tf32_rne_rhs_cache_insert(cache_key, b, b_rne)
        b = b_rne
    am, ak = a.stride()
    bk, bn = b.stride()
    cm, cn = c.stride()
    allow_tf32 = _allow_tf32()
    with torch_device_fn.device(a.device):
        mm_direct_fused[(triton.cdiv(M, 64) * triton.cdiv(N, 128),)](
            a, b, c, M, N, K,
            am, ak, bk, bn, cm, cn,
            SPLIT_K=split_k, BLOCK_M=64, BLOCK_N=128, BLOCK_K=32,
            ALLOW_TF32=allow_tf32,
            B_RNE_PREPACKED=prepack_rhs,
            INDEX_64=not (allow_tf32 and _direct_offsets_fit_i32(M, N, K, am, ak, bk, bn, cm, cn, split_k)),
            num_warps=4, num_stages=1,
        )
    return c


def _direct_out_safe(a, b, out):
    return (
        out.dtype is torch.float32 and out.device == a.device
        and tuple(out.shape) == (a.shape[0], b.shape[1])
        and (out.stride(0) >= out.shape[1] * out.stride(1) > 0
             or out.stride(1) >= out.shape[0] * out.stride(0) > 0)
        and out.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
        and out.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
    )


def _ordered_direct(a, b, out, M, N, K):
    # Reject products outside the ordered kernel's existing workload range
    # before querying tensor layouts, precision policy, or RHS preparation.
    # Inference calls this selector for every MM, including small products.
    if not (M >= 16384 and 64 <= K <= 1024 and 128 <= N <= 1024 and M * N >= 2**22):
        return None
    if os.getenv("FLAG_GEMS_PPU_ORDERED_DIRECT_MM", "1") == "0":
        return None
    if out is not None and not _direct_out_safe(a, b, out):
        return None
    # The existing inference kernel can read a transposed RHS directly. Keep
    # that route when it needs no preparation; ordered MM would add a copy or
    # rounding launch. Training and products that already prepare RHS retain
    # the ordered implementation and its established accumulation order.
    if (
        os.getenv("FLAG_GEMS_PPU_AVOID_REDUNDANT_MM_PACK", "1") != "0"
        and _should_direct(a, b)
        and not _direct_pack_profitable(a, b)
        and not _tf32_rne_rhs_prepack_enabled()
    ):
        return None
    from .mm_ordered_direct import try_mm

    return try_mm(
        a, b, out, _ppu_h100_splitk_parts(M, N, K) or 1, _allow_tf32(),
        mm_direct_fused, _direct_offsets_fit_i32,
    )


def _long_pipeline(a, b, out, M, N, K):
    if K <= 8192 or not (32 <= M <= 1024 and 32 <= N <= 1024):
        return None
    if os.getenv("FLAG_GEMS_PPU_LONG_MM_PIPELINE", "1") == "0":
        return None
    if is_syrk_transpose_pair(a, b):
        return None
    if out is not None and not _direct_out_safe(a, b, out):
        return None
    from .mm_long_pipeline import try_mm

    return try_mm(a, b, out, mm_direct_fused, _allow_tf32())


def mm(a, b):
    capture_real_operands(
        "mm", [a, b],
        flops=2 * int(a.shape[0]) * int(b.shape[1]) * int(a.shape[1]),
        output_elements=int(a.shape[0]) * int(b.shape[1]),
    )
    device = a.device
    M, K = a.shape
    assert K == b.shape[0], "incompatible dimensions"
    N = b.shape[1]
    if M == 0 or N == 0:
        return torch.empty((M, N), device=device, dtype=get_higher_dtype(a.dtype, b.dtype))
    if K == 0:
        # The peeled final tile starts at -BLOCK_K when K is zero. Produce
        # the empty dot product without accessing nonexistent input storage.
        return torch.zeros((M, N), device=device, dtype=get_higher_dtype(a.dtype, b.dtype))
    if is_syrk_transpose_pair(a, b):
        M, K = a.shape
        c = _native_output.empty_for_overwrite((M, M), device=device, dtype=a.dtype)
        return syrk_mm(a, c, M, K)
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    if K > 1 and N == 1 and _allow_tf32():
        result = mm_gemv(a, b, None, enabled=True)
        if result is not None:
            return result
    if K == 1 and _allow_tf32():
        result = rank_one(a, b, None, enabled=True)
        if result is not None:
            return result
    result = _ordered_direct(a, b, None, M, N, K)
    if result is not None:
        return result
    result = _long_pipeline(a, b, None, M, N, K)
    if result is not None:
        return result
    use_direct = _should_direct(a, b)
    tf32_rne_prepack = _tf32_rne_rhs_prepack_enabled()
    if use_direct and _direct_pack_profitable(a, b) and not tf32_rne_prepack:
        b = b.contiguous()
    elif not use_direct and _DIRECT_ENABLED:
        b = _maybe_pack_rhs(a, b)
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    allocate_full_write = use_direct and (
        _allow_tf32() or (_native_output.ENABLED and not torch.is_grad_enabled())
    )
    c = (
        empty_full_write((M, N), device=device, dtype=c_dtype)
        if allocate_full_write
        else _native_output.empty_for_overwrite((M, N), device=device, dtype=c_dtype)
        if c_dtype == torch.float32
        else torch.empty((M, N), device=device, dtype=c_dtype)
    )
    # l2_cache_size = get_l2_cache_size()
    sm_count = get_sm_count()
    if use_direct:
        return _direct_mm(a, b, c, M, N, K)
    if ppu_h100_fp32_splitk_scenario(a, b, M, N, K):
        return ppu_h100_fp32_splitk_mm(a, b, c, M, N, K)
    if streamk_scenario(a, b, M, N, K):
        return streamk_mm(a, b, c, M, N, K, sm_count=sm_count)
    else:
        return general_mm(a, b, c, M, N, K)


def mm_out(a, b, *, out):
    capture_real_operands(
        "mm", [a, b],
        flops=2 * int(a.shape[0]) * int(b.shape[1]) * int(a.shape[1]),
        output_elements=int(a.shape[0]) * int(b.shape[1]),
    )
    M, K = a.shape
    assert K == b.shape[0], "incompatible dimensions"
    N = b.shape[1]
    if M == 0 or N == 0:
        return out
    if K == 0:
        from .fill import fill_scalar_

        return fill_scalar_(out, 0)
    if is_syrk_transpose_pair(a, b):
        M, K = a.shape
        return syrk_mm(a, out, M, K)
    # handle non-contiguous inputs if necessary
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # checks constraints
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    if K > 1 and N == 1 and _allow_tf32():
        result = mm_gemv(a, b, out, enabled=True)
        if result is not None:
            return result
    if K == 1 and _allow_tf32():
        result = rank_one(a, b, out, enabled=True)
        if result is not None:
            return result
    result = _ordered_direct(a, b, out, M, N, K)
    if result is not None:
        return result
    result = _long_pipeline(a, b, out, M, N, K)
    if result is not None:
        return result
    use_direct = _should_direct(a, b)
    tf32_rne_prepack = _tf32_rne_rhs_prepack_enabled()
    if use_direct and _direct_pack_profitable(a, b) and not tf32_rne_prepack:
        b = b.contiguous()
    elif not use_direct and _DIRECT_ENABLED:
        b = _maybe_pack_rhs(a, b)
    # l2_cache_size = get_l2_cache_size()
    sm_count = get_sm_count()
    if use_direct and _direct_out_safe(a, b, out):
        return _direct_mm(a, b, out, M, N, K)
    if ppu_h100_fp32_splitk_scenario(a, b, M, N, K):
        return ppu_h100_fp32_splitk_mm(a, b, out, M, N, K)
    if streamk_scenario(a, b, M, N, K):
        return streamk_mm(a, b, out, M, N, K, sm_count=sm_count)
    else:
        return general_mm(a, b, out, M, N, K)
