"""Scoped FP16 inference on T-Head with the Protenix Torch triangle backend."""

import weakref

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")


@pytest.fixture(params=["native", "gems"])
def fp16_scope(request):
    pytest.importorskip("protenix.model.triangular.triangular")
    from flag_gems.patches.protenix import use_protenix_fp16
    from flag_gems.patches.protenix_fp16 import native_protenix_fp16

    if request.param == "native":
        return native_protenix_fp16, False
    return use_protenix_fp16, True


@pytest.mark.parametrize("heads,rows,cols", [(2, 5, 7), (128, 257, 128)])
@torch.no_grad()
def test_fp16_triangle_product(fp16_scope, heads, rows, cols):
    from protenix.model.triangular import triangular

    scope, gems = fp16_scope
    a = torch.ones(heads, rows, 16, dtype=torch.float16, device="cuda")
    b = torch.zeros(heads, 16, cols, dtype=torch.float16, device="cuda")
    # One head exceeds half's finite range. Other heads detect rounding the
    # result to half before handing the FP32 tensor to layer normalization.
    a[0].fill_(64)
    b[0].fill_(64)
    b[1:, 0].fill_(1)
    b[1:, 1].fill_(2.0**-12)
    a[1:, 1::2, 0] = 2
    b[1:, 0, 1::2] = -1
    with torch.autocast("cuda", enabled=False):
        expected = torch.bmm(a, b, out_dtype=torch.float32)
    assert expected[0, 0, 0].item() == 65536
    assert expected[1, 0, 0].item() == 1 + 2.0**-12
    with scope() as calls, torch.autocast("cuda", dtype=torch.float16):
        actual = triangular.torch.matmul(a, b)
        if gems and heads == 128:
            assert calls["triangle_layout"] == 1
    assert actual.dtype == torch.float32 and actual.isfinite().all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp16_triangle_preserves_autograd(fp16_scope):
    from protenix.model.triangular import triangular

    scope, _ = fp16_scope
    a = torch.randn(3, 5, 16, device="cuda", dtype=torch.float16, requires_grad=True)
    b = torch.randn(3, 16, 7, device="cuda", dtype=torch.float16, requires_grad=True)
    with torch.enable_grad():
        with torch.autocast("cuda", dtype=torch.float16):
            expected = torch.matmul(a, b)
        reference = torch.autograd.grad(expected.sum(), (a, b))
        with scope():
            with torch.autocast("cuda", dtype=torch.float16):
                actual = triangular.torch.matmul(a, b)
            gradients = torch.autograd.grad(actual.sum(), (a, b))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(gradients, reference, rtol=0, atol=0)
    with scope(), torch.no_grad(), torch.autocast("cuda", enabled=False):
        result = triangular.torch.matmul(a, b)
        torch.testing.assert_close(result, torch.matmul(a, b), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("dim_size", [None, 6])
@torch.no_grad()
def test_fp16_atom_segment_mean(fp16_scope, dtype, dim_size):
    from protenix.model import utils

    scope, _ = fp16_scope

    def features(values):
        # Vary both the batch and the channels, including a partial channel tile.
        rows = torch.tensor(values, dtype=dtype)[:, None]
        x = rows * (1 - 2 * (torch.arange(131) % 2)).to(dtype)
        if dtype == torch.float32:
            x = torch.stack((x, -x / 2))
        return x.contiguous().cuda()

    index = torch.tensor([0, 0, 2, 2, 2, 4], device="cuda")
    groups = dim_size or 5
    # The intermediate sum 80000 must stay in FP32. Empty groups are zero.
    src = features([40000, 40000, 1, 2, 6, -4])
    expected = features([40000, 0, 3, 0, -4, 0][:groups])
    with scope() as calls, torch.autocast("cuda", dtype=torch.float16):
        actual = utils.scatter(src, index, dim=-2, dim_size=dim_size, reduce="mean")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert calls["ordered_mean"] == 1

        # The last index need not be the largest. Stable ordering preserves
        # the summation order within each group and leaves empty groups zero.
        mixed = torch.tensor([2, 0, 4, 0, 2, 2], device="cuda")
        actual = utils.scatter(
            features([1, 2, -4, 8, 5, 6]),
            mixed,
            dim=-2,
            dim_size=dim_size,
            reduce="mean",
        )
        expected = features([5, 0, 4, 0, -4, 0][:groups])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert calls["ordered_mean"] == 2


@pytest.mark.parametrize("dim_size", [None, 3])
@torch.no_grad()
def test_fp16_interleaved_mean_range(fp16_scope, dim_size):
    from protenix.model import utils

    scope, _ = fp16_scope
    index = torch.tensor([1, 0, 1, 0], device="cuda")
    src = torch.tensor([[40000], [2], [40000], [4]], dtype=torch.float16, device="cuda")
    expected = src.new_tensor([[3], [40000], [0]])[: dim_size or 2]
    with scope() as calls:
        actual = utils.scatter(src, index, dim=-2, dim_size=dim_size, reduce="mean")
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert calls["ordered_mean"] == 1


@torch.no_grad()
def test_fp16_scatter_invalid_index_fallback(fp16_scope, monkeypatch):
    from protenix.model import utils

    scope, _ = fp16_scope
    src = torch.ones(3, 16, device="cuda", dtype=torch.float16)

    def reject_invalid_index(src, index, dim=-1, out=None, dim_size=None, reduce="sum"):
        # Avoid triggering an asynchronous device assertion in scatter_add_.
        assert dim == -2 and dim_size == 4 and reduce == "mean"
        raise IndexError("native scatter")

    monkeypatch.setattr(utils, "scatter", reject_invalid_index)
    with scope() as calls:
        for values in ([-1, 0, 2], [0, 1, 4], [3, -1, 1], [0, 4, 1]):
            index = torch.tensor(values, device="cuda")
            with pytest.raises(IndexError, match="native scatter"):
                utils.scatter(src, index, dim=-2, dim_size=4, reduce="mean")
        assert calls["ordered_mean"] == 0


@pytest.mark.parametrize("mask_dtype", [torch.float16, torch.float32])
@torch.no_grad()
def test_fp16_triangle_attention(fp16_scope, mask_dtype):
    from protenix.model.triangular import layers

    scope, gems = fp16_scope
    raw = torch.randn(3, 4, 31, 2, 32, device="cuda", dtype=torch.float16)
    q, k, v = raw.transpose(2, 3).unbind()
    mask = torch.randn(4, 1, 1, 31, device="cuda", dtype=mask_dtype)
    mask[..., -1] = -float("inf")
    pair = torch.randn(31, 31, 2, device="cuda", dtype=q.dtype).permute(2, 0, 1)[None]
    biases = ([], [mask], [mask, pair[:, :, :1]], [mask, pair])
    with torch.autocast("cuda", dtype=torch.float16):
        refs = [layers._attention(q, k, v, b) for b in biases]
        with scope() as calls:
            for i, (b, ref) in enumerate(zip(biases, refs)):
                actual = layers._attention(q, k, v, b)
                assert actual.dtype == ref.dtype == torch.float16
                assert actual.isfinite().all()
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
                if gems:
                    assert calls["half_pair_bias"] == int(i == len(biases) - 1)


@pytest.mark.parametrize("pair_rows", [1, 8])
@torch.no_grad()
def test_fp16_release_attention_scores(monkeypatch, pair_rows):
    pytest.importorskip("protenix.model.triangular.triangular")
    from protenix.model.triangular import layers

    from flag_gems.patches.protenix import use_protenix_fp16

    q, k, v = torch.randn(3, 4, 2, 8, 16, device="cuda", dtype=torch.float16)
    mask = torch.randn(4, 1, 1, 8, device=q.device)
    pair = torch.randn(1, 2, pair_rows, 8, device=q.device, dtype=q.dtype)
    matmul = torch.matmul
    softmax = layers.softmax_no_cast
    logits = []
    released = []

    def observe_softmax(scores, dim):
        logits.append(weakref.ref(scores))
        return softmax(scores, dim)

    def observe_matmul(left, right):
        if right is v:
            released.append(logits[-1]() is None)
        return matmul(left, right)

    with torch.autocast("cuda", dtype=torch.float16):
        expected = layers._attention(q, k, v, [mask, pair])
        monkeypatch.setattr(layers, "softmax_no_cast", observe_softmax)
        monkeypatch.setattr(torch, "matmul", observe_matmul)
        with use_protenix_fp16() as calls:
            actual = layers._attention(q, k, v, [mask, pair])
            assert calls["half_pair_bias"] == int(pair_rows == 8)
    assert released == [True]
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@torch.no_grad()
def test_fp16_preserve_native_math():
    pytest.importorskip("protenix.model.triangular.triangular")
    from protenix.model import utils
    from protenix.model.modules import pairformer, primitives
    from protenix.model.triangular import layers, triangular

    from flag_gems.patches.protenix import use_protenix_fp16

    def bindings():
        return (
            triangular.torch,
            primitives.Transition.forward,
            utils.scatter,
            pairformer.MSAStack.inference_forward,
            layers.OpenFoldLayerNorm.forward,
            layers._attention,
            primitives._local_attention,
        )

    original = bindings()
    q = torch.randn(4, 2, 8, 16, device="cuda", dtype=torch.float16)
    mask = torch.randn(4, 1, 1, 8, device=q.device)
    pair = torch.randn(1, 2, 8, 8, device=q.device, dtype=q.dtype)
    with torch.autocast("cuda", dtype=torch.float16):
        expected = layers._attention(q, q, q, [mask, pair])
        with pytest.raises(RuntimeError, match="cleanup"):
            with use_protenix_fp16(preserve_native_math=True) as calls:
                assert bindings()[:5] == original[:5]
                assert layers._attention is not original[5]
                assert primitives._local_attention is not original[6]
                actual = layers._attention(q, q, q, [mask, pair])
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                assert calls["half_pair_bias"] == 1 and sum(calls.values()) == 1
                raise RuntimeError("cleanup")
    assert bindings() == original
    with use_protenix_fp16() as default:
        assert default.keys() == calls.keys()
        assert all(a is not b for a, b in zip(bindings()[:4], original[:4]))
        assert layers.OpenFoldLayerNorm.forward is original[4]
    assert bindings() == original


def test_preserve_native_math_requires_fp16():
    from flag_gems.patches.protenix import _inference_kernels

    with pytest.raises(ValueError, match="preserve_native_math"):
        with _inference_kernels(0, half=False, preserve_native_math=True):
            pass


def test_fp16_cleanup_and_fp32_scope(fp16_scope):
    from protenix.model import utils
    from protenix.model.modules import primitives
    from protenix.model.triangular import layers, triangular

    from flag_gems.patches.protenix import use_protenix_fp32

    scope, _ = fp16_scope

    def bindings():
        return (
            torch.matmul,
            triangular.torch,
            primitives.Transition.forward,
            utils.scatter,
            layers._attention,
            primitives._local_attention,
            layers.OpenFoldLayerNorm.forward,
        )

    original = bindings()
    with pytest.raises(RuntimeError, match="cleanup"):
        with scope() as calls:
            assert isinstance(calls, dict)
            assert torch.matmul is original[0]
            raise RuntimeError("cleanup")
    assert bindings() == original

    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        q = torch.randn(4, 2, 8, 16, device="cuda", dtype=torch.float32)
        mask = torch.randn(4, 1, 1, 8, device=q.device)
        pair = torch.randn(1, 2, 8, 8, device=q.device)
        expected = layers._attention(q, q, q, [mask, pair])
        with use_protenix_fp32() as calls:
            assert bindings()[:4] == original[:4]
            actual = layers._attention(q, q, q, [mask, pair])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
            assert calls["pair_bias_softmax"] == 1
    assert bindings() == original


@pytest.mark.parametrize(
    "high,expected_replays",
    [(12.0, 0), (30000.0, 1), (40000.0, 1), (-40000.0, 1)],
)
@torch.no_grad()
def test_msa_projection_and_residual_range(fp16_scope, high, expected_replays):
    """Exercise an overflowing projection or residual in just the last chunk."""
    from protenix.model.modules import pairformer

    scope, _ = fp16_scope
    weight = torch.full((1, 1), 2.0, device="cuda")
    modes = []

    class Block:
        training = False

        def msa_pair_weighted_averaging(self, rows, pair):
            return torch.zeros_like(rows)

        def transition_m(self, rows):
            modes.append(torch.is_autocast_enabled())
            return torch.nn.functional.linear(rows, weight)

    values = torch.tensor([1.5, -2.0, high], device="cuda", dtype=torch.float16)
    m = values.view(-1, 1, 1)
    z = torch.zeros(1, 1, 1, dtype=m.dtype, device=m.device)
    expected = m.float() * 3
    with scope() as calls, torch.autocast("cuda", dtype=torch.float16):
        out = pairformer.MSAStack.inference_forward(Block(), m, z, chunk_size=2)
    assert calls["msa_fp32_chunks"] == expected_replays
    assert modes == [True, True] + [False] * expected_replays
    assert out.dtype == (torch.float32 if expected_replays else torch.float16)
    torch.testing.assert_close(out.float(), expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@torch.no_grad()
def test_msa_invalid_in_both_precisions(fp16_scope, dtype):
    from protenix.model.modules import pairformer

    scope, _ = fp16_scope

    class Block:
        training = False

        def msa_pair_weighted_averaging(self, rows, pair):
            return torch.zeros_like(rows)

        def transition_m(self, rows):
            return torch.full_like(rows, float("nan"))

    x = torch.ones((2, 1, 1), device="cuda", dtype=dtype)
    before = x.clone()
    saved = pairformer.MSAStack.inference_forward
    with pytest.raises(FloatingPointError, match="MSA update"):
        with scope(), torch.autocast("cuda", dtype=torch.float16):
            pairformer.MSAStack.inference_forward(Block(), x, x, chunk_size=1)
    assert saved is pairformer.MSAStack.inference_forward
    torch.testing.assert_close(x, before, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@torch.no_grad()
def test_segment_single_atom_stride(fp16_scope, dtype):
    from protenix.model import utils

    scope, _ = fp16_scope
    src = torch.arange(10, device="cuda", dtype=dtype).view(2, 5, 1).transpose(1, 2)
    idx = torch.tensor([0], device="cuda")
    with scope():
        means = utils.scatter(src, idx, dim=-2, reduce="mean")
    torch.testing.assert_close(means, src, atol=0, rtol=0)


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("chunk", [1, 2, 4])
@torch.no_grad()
def test_msa_isolates_overflowing_sequences(fp16_scope, first, chunk):
    from protenix.model.modules import pairformer

    scope, _ = fp16_scope
    weight = torch.full((1, 1), 2.0, device="cuda")
    replays = []

    def update(rows):
        if not torch.is_autocast_enabled():
            replays.append(rows.size(0))
        return torch.nn.functional.linear(rows, weight)

    class Block:
        training = False

        def msa_pair_weighted_averaging(self, rows, pair):
            return update(rows) if first else torch.zeros_like(rows)

        def transition_m(self, rows):
            return torch.zeros_like(rows) if first else update(rows)

    x = torch.tensor(
        [1.0009765625, 40000, -2.0, -40000], device="cuda", dtype=torch.float16
    ).view(-1, 1, 1)
    before = x.clone()
    expected = torch.tensor(
        [3.00390625, 120000, -6, -120000], device="cuda", dtype=torch.float32
    ).view_as(x)
    with scope(), torch.autocast("cuda", dtype=torch.float16):
        out = pairformer.MSAStack.inference_forward(Block(), x, x[:1], chunk_size=chunk)
    assert sum(replays) == 2
    torch.testing.assert_close(out, expected, atol=0, rtol=0)
    torch.testing.assert_close(x, before, atol=0, rtol=0)
