from importlib import import_module
from unittest.mock import patch

import pytest
import torch

import flag_gems

pytestmark = [
    pytest.mark.scaled_dot_product_attention,
    pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU"),
]


@pytest.mark.parametrize("rows,cols,head_dim", [(73, 97, 24), (213, 305, 64)])
def test_math_sdpa_output_and_weights(rows, cols, head_dim):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mod = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    two_outputs = torch.ops.aten._scaled_dot_product_attention_math.default
    gen = torch.Generator(device=flag_gems.device).manual_seed(426)
    q, k, v = (
        torch.randn(
            (1, n, 3, head_dim),
            device=flag_gems.device,
            dtype=torch.bfloat16,
            generator=gen,
        ).transpose(1, 2)
        for n in (rows, cols, cols)
    )
    scale = 0.135
    with flag_gems.use_gems(), sdpa_kernel(SDPBackend.MATH):
        original, weights = two_outputs(q, k, v, scale=scale)
        assert weights.shape == (1, 3, rows, cols)
        with (
            patch.object(mod, "_MIN_WEIGHT_BYTES", 1),
            patch.object(mod, "_stream_output", wraps=mod._stream_output) as traced,
        ):
            actual = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=scale
            )
            assert traced.call_count == 1
        assert torch.equal(actual, original)
    qc, kc, vc = (t.cpu().double() for t in (q, k, v))
    expected = ((qc @ kc.mT) * scale).softmax(-1) @ vc
    assert (actual.cpu().double() - expected).norm() / expected.norm() < 0.006


def test_output_sdpa_wide_queries_with_uneven_tail():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    device = torch.device(flag_gems.device)
    units = torch.cuda.get_device_properties(device).multi_processor_count
    heads, dim, cols = 4, 48, 257
    rows = 128 * ((2 * units + heads - 1) // heads) + 7
    gen = torch.Generator(device=device).manual_seed(473)
    q, k, v = (
        torch.randn(
            (1, n, heads, dim), device=device, dtype=torch.bfloat16, generator=gen
        ).transpose(1, 2)
        for n in (rows, cols, cols)
    )
    mod = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    with (
        flag_gems.use_gems(),
        sdpa_kernel(SDPBackend.MATH),
        patch.object(mod, "_MIN_WEIGHT_BYTES", 1),
        patch.object(mod, "_stream_output", wraps=mod._stream_output) as traced,
    ):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        assert traced.call_count == 1
    chosen = [0, 127, 128, rows // 2, rows - 1]
    qc = q[:, :, chosen].cpu().double()
    expected = ((qc @ k.cpu().double().mT) * dim**-0.5).softmax(-1) @ v.cpu().double()
    actual = out[:, :, chosen].cpu().double()
    assert (actual - expected).norm() / expected.norm() < 0.006


def test_math_sdpa_output_preserves_masked_autograd():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    mod = import_module("flag_gems.runtime.backend._thead.ops.sdpa_output")
    q, k, v = (
        torch.randn(
            1,
            2,
            n,
            32,
            dtype=torch.bfloat16,
            device=flag_gems.device,
            requires_grad=True,
        )
        for n in (61, 95, 95)
    )
    mask = torch.zeros((1, 2, 61, 95), device=q.device, dtype=q.dtype)
    mask[..., ::4] = -3
    with (
        flag_gems.use_gems(),
        sdpa_kernel(SDPBackend.MATH),
        patch.object(mod, "_MIN_WEIGHT_BYTES", 1),
    ):
        with patch.object(mod, "_stream_output", wraps=mod._stream_output) as fast:
            actual = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=mask
            )
            assert fast.call_count == 0
        expected, _ = torch.ops.aten._scaled_dot_product_attention_math.default(
            q, k, v, mask
        )
        assert torch.equal(actual, expected)
        derivatives = torch.autograd.grad(actual.float().sum(), (q, k, v))
        baseline = torch.autograd.grad(expected.float().sum(), (q, k, v))
        assert all(torch.equal(a, b) for a, b in zip(derivatives, baseline))


@pytest.mark.parametrize("mask_type", ["additive", "boolean"])
@pytest.mark.parametrize("mode", [torch.inference_mode, torch.no_grad])
def test_masked_public_sdpa_matches_fp64(mask_type, mode):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    gen = torch.Generator().manual_seed(5477)
    q, k, v = (
        torch.randn((2, length, 4, 48), generator=gen).transpose(1, 2)
        for length in (69, 87, 87)
    )
    mask = torch.randn((1, 4, 69, 87), generator=gen)
    if mask_type == "boolean":
        mask = mask > 0
        mask[..., -1, :] = False
    else:
        mask *= 0.4
        mask[..., -1, :] = -torch.inf

    scale = 0.17
    logits = (q.double() @ k.double().mT) * scale
    if mask_type == "boolean":
        logits = logits.masked_fill(~mask, -torch.inf)
    else:
        logits = logits + mask
    expected = logits.softmax(-1).nan_to_num() @ v.double()

    with mode(), flag_gems.use_gems(), sdpa_kernel(SDPBackend.MATH):
        args = tuple(x.to(flag_gems.device) for x in (q, k, v, mask))
        actual = torch.nn.functional.scaled_dot_product_attention(*args, scale=scale)
    result = actual.cpu().double()
    assert torch.isfinite(result).all()
    assert torch.count_nonzero(result[..., -1, :]) == 0
    assert (result - expected).norm() / expected.norm() < 0.002
