"""FP16 triangle attention bias fusion on T-Head with native softmax and PV."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")


@pytest.fixture
def add_bias():
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_half_pair_bias_,
    )

    return try_half_pair_bias_


def _assert_bits_equal(a, b):
    assert a.dtype == b.dtype == torch.float16
    assert torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("mask_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("pair_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize(
    "shape,strided",
    [
        ((1, 1, 1, 1), False),
        ((3, 2, 19, 31), True),
        ((5, 3, 13, 129), False),
        ((7, 8, 29, 245), True),
        ((2, 4, 9, 600), True),
        ((1, 2, 3, 2048), False),
    ],
)
@torch.no_grad()
def test_half_pair_bias(add_bias, mask_dtype, pair_dtype, shape, strided):
    b, h, q, k = shape
    torch.manual_seed(439)
    x = torch.randn(shape, device="cuda", dtype=torch.float16)
    mask = torch.randn(k, b, device="cuda", dtype=mask_dtype).T[:, None, None, :]
    pair = torch.randn(q, k, h, device="cuda", dtype=pair_dtype).permute(2, 0, 1)[None]
    if not strided:
        mask, pair = mask.contiguous(), pair.contiguous()
    if b > 1:
        mask[-1].fill_(-float("inf"))  # All keys masked across heads and queries.
    if q > 1:
        pair[0, 0, 0, :] = -float("inf")
        pair[0, 0, 1, 0] = -float("inf")
    m, p = mask.cpu(), pair.cpu()
    expected = x.clone().add_(mask).add_(pair)
    assert add_bias(x, mask, pair) is x
    _assert_bits_equal(x, expected)
    if b > 1:
        assert torch.isneginf(x[-1]).all()
    assert torch.equal(mask.cpu(), m)
    assert torch.equal(pair.cpu(), p)


@torch.no_grad()
def test_half_rounding_and_nonfinite(add_bias):
    x = torch.tensor(
        [
            [2048, 0, 2, -1],
            [0, 2048, 2, -1],
            [0, 65504, 0, 0],
            [0, 0, 0, 0],
            [0, 65504, 0, 0],
            [float("nan"), 0, 0, 0],
        ],
        device="cuda",
        dtype=torch.float16,
    )[None, None]
    mask = torch.tensor([1, 0, 0, 0], device="cuda", dtype=torch.float32)[
        None, None, None
    ]
    pair = torch.tensor(
        [
            [-2048, 0, -2, 1],  # First add rounds 2049 to 2048.
            [2047, 1, 2046, 2049],  # Second add rounds 2049 to 2048.
            [0, 65504, 0, 0],  # Overflow generates +inf.
            [-1e9, -1e9, -1e9, -1e9],  # All keys masked.
            [-33, -65536, -32, -1e9],  # FP32 bias must stay finite until added.
            [0, 0, 0, 0],
        ],
        device="cuda",
        dtype=torch.float32,
    )[None, None]
    native = x.clone().add_(mask).add_(pair)
    logits = add_bias(x, mask, pair)
    assert logits is x
    assert (logits[0, 0, 0] == 0).all()
    assert (logits[0, 0, 1] == 2048).all()
    assert torch.isposinf(logits[0, 0, 2, 1])
    assert torch.isneginf(logits[0, 0, 3]).all()
    assert logits[0, 0, 4, 1] == -32
    assert logits[0, 0, 5, 0].isnan()
    # NaNs can carry different payloads across the two cast implementations.
    assert torch.equal(logits.isnan(), native.isnan())
    _assert_bits_equal(logits[~logits.isnan()], native[~native.isnan()])


def test_half_guards_leave_scores_untouched(add_bias):
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_pair_bias_softmax_,
    )

    x = torch.randn(3, 2, 7, 7, device="cuda", dtype=torch.float16)
    saved = x.clone()
    mask = torch.randn(3, 1, 1, 7, device="cuda")
    pair = torch.randn(1, 2, 7, 7, device="cuda")
    with torch.enable_grad():
        assert add_bias(x, mask, pair) is None
    with torch.no_grad():
        assert try_pair_bias_softmax_(x, mask, pair) is None
        assert add_bias(x, mask, x[:1]) is None
        assert add_bias(x, x[:, :1, :1], pair) is None
        assert add_bias(x.transpose(2, 3), mask, pair) is None
        assert add_bias(x[:1].expand_as(x), mask, pair) is None
        assert add_bias(x.float(), mask, pair) is None
        assert add_bias(x, mask.bfloat16(), pair) is None
        assert add_bias(x, mask, pair.double()) is None
        assert add_bias(x, mask.cpu(), pair) is None
        assert add_bias(x, mask.cpu().to_sparse(), pair) is None
        assert add_bias(x, mask, pair[:, :, :1]) is None
        assert add_bias(x, mask[:1], pair) is None
        assert add_bias(x, None, pair) is None
        assert add_bias(x[:, :, :0], mask, pair) is None
        wide = x.new_zeros((1, 1, 1, 2049))
        assert add_bias(wide, wide.clone(), wide.clone()) is None
        assert torch.equal(x, saved)


@pytest.mark.parametrize("n", [86, 245, 600])
@torch.inference_mode()
def test_half_autocast_attention(add_bias, n):
    torch.manual_seed(3407)
    b, h, d = 3, 4, 32
    q, k, v = torch.randn(3, b, h, n, d, device="cuda")
    q = q / d**0.5
    mask = torch.zeros(b, 1, 1, n, device="cuda")
    mask[:, :, :, -3:] = -1e9
    pair = torch.randn(n, n, h, device="cuda").half().permute(2, 0, 1)[None]
    with torch.autocast("cuda", dtype=torch.float16):
        scores = q @ k.transpose(-1, -2)
        assert scores.dtype == torch.float16
        reference = scores.clone().add_(mask).add_(pair)
        native = reference.softmax(-1)
        expected = native @ v
        logits = add_bias(scores, mask, pair)
        _assert_bits_equal(logits, reference)
        softmax = logits.softmax(-1)
        assert native.dtype == softmax.dtype
        assert torch.equal(native, softmax)
        _assert_bits_equal(softmax.half(), native.half())
        _assert_bits_equal(softmax @ v, expected)
