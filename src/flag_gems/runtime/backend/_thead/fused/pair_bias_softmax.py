"""FP32 softmax with a key bias and a shared per-head pair bias on T-Head."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _pair_bias_softmax(
    scores,
    mask,
    pair,
    rows,
    HEADS: tl.constexpr,
    QUERIES: tl.constexpr,
    KEYS: tl.constexpr,
    MASK_STRIDES: tl.constexpr,
    PAIR_STRIDES: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
):
    # Each program owns complete rows, including both reads and the final write.
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_KEYS)
    valid = (row[:, None] < rows) & (col[None, :] < KEYS)
    offset = row[:, None] * KEYS + col[None, :]
    batch = row // (HEADS * QUERIES)
    head = (row // QUERIES) % HEADS
    query = row % QUERIES
    m = batch[:, None] * MASK_STRIDES[0] + col[None, :] * MASK_STRIDES[1]
    p = head * PAIR_STRIDES[0] + query * PAIR_STRIDES[1]
    p = p[:, None] + col[None, :] * PAIR_STRIDES[2]

    x = tl.load(scores + offset, valid, other=0.0)
    # Keep the two FP32 additions in model order. Combining the biases first
    # loses small residuals when the first addition cancels a large logit.
    x = x + tl.load(mask + m, valid, other=0.0)
    x = x + tl.load(pair + p, valid, other=0.0)
    x = tl.where(valid, x, -float("inf"))
    numer = tl.exp(x - tl.max(x, 1)[:, None])
    prob = numer / tl.sum(numer, 1)[:, None]
    tl.store(scores + offset, prob, valid)


def _eligible(tensor, device):
    return (
        type(tensor) in (torch.Tensor, torch.nn.Parameter)
        and tensor.layout == torch.strided
        and tensor.dtype == torch.float32
        and tensor.device == device
        and not tensor.is_neg()
        and not tensor.has_names()
        and sum((n - 1) * s for n, s in zip(tensor.shape, tensor.stride())) < 2**31
    )


def try_pair_bias_softmax_(scores, mask, pair):
    """Consume fresh contiguous [B,H,Q,K] scores. Return None without mutation on a miss."""
    if (
        torch.is_grad_enabled()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or not scores.is_cuda
        or scores.ndim != 4
        or not scores.is_contiguous()
        or not 0 < scores.numel() < 2**31
        or not 1 <= scores.size(-1) <= 2048
        or not all(_eligible(t, scores.device) for t in (scores, mask, pair))
    ):
        return None
    batch, heads, queries, keys = scores.shape
    if (
        mask.shape != (batch, 1, 1, keys)
        or pair.shape != (1, heads, queries, keys)
        or torch._C._overlaps(scores, mask)
        or torch._C._overlaps(scores, pair)
    ):
        return None
    rows = batch * heads * queries
    block = triton.next_power_of_2(keys)
    tile = max(1, min(8, 1024 // block))
    with torch_device_fn.device(scores.device):
        _pair_bias_softmax[(triton.cdiv(rows, tile),)](
            scores,
            mask,
            pair,
            rows,
            heads,
            queries,
            keys,
            (mask.stride(0), mask.stride(3)),
            pair.stride()[1:],
            tile,
            block,
            num_warps=max(4, tile),
            num_stages=1,
        )
    return scores
