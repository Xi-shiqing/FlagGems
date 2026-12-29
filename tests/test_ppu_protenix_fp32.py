"""Numerical and fallback checks for scoped FP32 Protenix inference."""

import pytest
import torch

import flag_gems

pytestmark = pytest.mark.skipif(flag_gems.vendor_name != "thead", reason="T-Head PPU")


@pytest.mark.parametrize(
    "shape",
    [
        (3, 2, 19, 31),
        (5, 3, 13, 129),
        (7, 8, 29, 245),
        (2, 1, 9, 600),
        (1, 2, 3, 2048),
        (1, 1, 1, 1),
    ],
)
@pytest.mark.parametrize("transposed", [True, False])
@torch.no_grad()
def test_pair_bias_softmax(shape, transposed):
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_pair_bias_softmax_,
    )

    b, h, q, k = shape
    x = torch.randn(*shape, device="cuda")
    mask = torch.randn((k, b) if transposed else (b, k), device="cuda")
    mask = (mask.T if transposed else mask)[:, None, None, :]
    pair = torch.randn((q, k, h), device="cuda").permute(2, 0, 1)[None]
    if not transposed:
        pair = pair.contiguous()
    # Exercise all-masked and partially masked rows as well as non-power-of-two tails.
    if q > 1:
        pair[0, 0, 0, :] = -float("inf")
        pair[0, 0, 1, 0] = -float("inf")
    m, p = mask.cpu(), pair.cpu()
    expected = ((x.cpu() + m) + p).double().softmax(-1).float()
    result = try_pair_bias_softmax_(x, mask, pair)
    assert result is x
    torch.testing.assert_close(
        result.cpu(), expected, atol=2e-6, rtol=1e-5, equal_nan=True
    )
    torch.testing.assert_close(mask.cpu(), m)
    torch.testing.assert_close(pair.cpu(), p)


def test_pair_bias_order_and_guards():
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_pair_bias_softmax_,
    )

    x = torch.full((3, 2, 5, 7), 2.0**26, device="cuda")
    mask = torch.full((3, 1, 1, 7), -(2.0**26), device=x.device)
    bias = torch.randn((1, 2, 5, 7), device=x.device)
    with torch.enable_grad():
        assert try_pair_bias_softmax_(x, mask, bias) is None
    with torch.no_grad():
        assert try_pair_bias_softmax_(x, mask, x[:1]) is None
        assert try_pair_bias_softmax_(x, mask, bias.half()) is None
        assert try_pair_bias_softmax_(x, mask, bias[:, :, :1]) is None
        assert try_pair_bias_softmax_(x.transpose(1, 2), mask, bias) is None
        assert try_pair_bias_softmax_(x, mask, bias.cpu()) is None
        assert torch.all(x == 2.0**26)
        result = try_pair_bias_softmax_(x, mask, bias)
        expected = bias.cpu().softmax(-1).expand_as(x.cpu())
        torch.testing.assert_close(result.cpu(), expected, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("width", [1, 7, 16, 32, 57, 64])
@pytest.mark.parametrize("affine", [False, True])
@torch.no_grad()
def test_narrow_norm(width, affine):
    from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
        try_narrow_inference_norm,
    )

    x = torch.randn(32768 // width + 7, width)
    x[::13] = 1
    w, b = (torch.randn(width) for _ in range(2)) if affine else (None, None)
    result = try_narrow_inference_norm(
        x.cuda(),
        (width,),
        w.cuda() if affine else None,
        b.cuda() if affine else None,
        1e-5,
    )
    ref = torch.nn.functional.layer_norm(
        x.double(),
        (width,),
        w.double() if affine else None,
        b.double() if affine else None,
        1e-5,
    )
    torch.testing.assert_close(result.cpu(), ref.float(), atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("width", [3, 7, 15, 16, 31, 32, 57, 63, 64])
@torch.no_grad()
def test_narrow_norm_small_variance(width):
    from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
        try_narrow_inference_norm,
    )

    # A reciprocal error on a constant row is magnified by rsqrt(eps).
    # On nearly constant rows, the exact mean may lie between FP32 values.
    values = torch.tensor([1.0, -1.0, 12.3, -12.3, 1024.0, -1024.0])
    base = values[:, None].expand(-1, width).clone()
    base[-2, 0] += 2**-13
    base[-1, -1] -= 2**-13
    x = base.repeat(1 + 32768 // base.numel(), 1)
    w = torch.linspace(-2.5, 2.5, width)
    b = torch.linspace(-0.01, 0.01, width)
    y = try_narrow_inference_norm(x.cuda(), (width,), w.cuda(), b.cuda(), 1e-5)
    ref = torch.nn.functional.layer_norm(
        x.double(), (width,), w.double(), b.double(), 1e-5
    )
    torch.testing.assert_close(y.cpu(), ref.float(), atol=2e-5, rtol=1e-5)


def test_narrow_norm_guards():
    from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
        try_narrow_inference_norm,
    )

    x = torch.randn(4096, 32, device="cuda")
    with torch.enable_grad():
        assert try_narrow_inference_norm(x, (32,), None, None, 1e-5) is None
    with torch.no_grad():
        for a in (x.cpu(), x.half(), x[:3], x[:, ::2], x.t()):
            assert try_narrow_inference_norm(a, a.shape[-1:], None, None, 1e-5) is None
        assert try_narrow_inference_norm(x, (32,), x, None, 1e-5) is None


def test_inference_scope():
    layers = pytest.importorskip("protenix.model.triangular.layers")
    from flag_gems.patches.protenix import use_protenix_fp32

    original = layers._attention, layers.OpenFoldLayerNorm.forward
    q = torch.randn(4, 2, 8, 16, device="cuda", requires_grad=True)
    mask = torch.randn(4, 1, 1, 8, device=q.device)
    bias = torch.randn(1, 2, 8, 8, device=q.device)
    with pytest.raises(RuntimeError, match="cleanup"):
        with use_protenix_fp32() as calls:
            layers._attention(q, q, q, [mask, bias]).sum().backward()
            assert q.grad.isfinite().all() and not any(calls.values())
            with torch.no_grad():
                for biases in ([], [mask], [mask, bias[:, :, :1]], [mask, bias]):
                    actual = layers._attention(q, q, q, biases)
                    expected = original[0](q, q, q, biases)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=3e-6)
                assert calls["pair_bias_softmax"] == 1
            raise RuntimeError("cleanup")
    assert (layers._attention, layers.OpenFoldLayerNorm.forward) == original


@pytest.mark.parametrize(
    "n,q,k", [(1, 8, 8), (16, 8, 12), (29, 6, 18), (45, 4, 8), (1836, 32, 128)]
)
@pytest.mark.parametrize("transposed", [False, True])
@torch.no_grad()
def test_window_mask(n, q, k, transposed):
    from flag_gems.runtime.backend._thead.fused.local_attention_bias import (
        try_local_attention_bias,
    )

    w = (n + q - 1) // q
    raw = torch.randn(1, w, q, k, 3).permute(0, 4, 1, 2, 3)
    if not transposed:
        raw = raw.contiguous()
    # Use a large projected bias to distinguish finite mask addition from overwrite.
    raw[..., 0] = 2.0**15
    x = raw.cuda()
    actual = try_local_attention_bias(x, n, q, k)
    qindex = torch.arange(w * q).view(w, q, 1)
    kindex = torch.arange(w)[:, None, None] * q + torch.arange(k) - (k - q) // 2
    valid = (qindex < n) & (kindex >= 0) & (kindex < n)
    reference = torch.where(valid, 0.0, -1e10) + raw
    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(x.cpu(), raw, rtol=0, atol=0)
    assert try_local_attention_bias(x, n + w * q, q, k) is None
    assert try_local_attention_bias(x.bfloat16(), n, q, k) is None
    with torch.enable_grad():
        assert try_local_attention_bias(x, n, q, k) is None


@pytest.mark.parametrize("length", [63, 64, 65])
@torch.no_grad()
def test_local_attention_scope(length):
    primitives = pytest.importorskip("protenix.model.modules.primitives")
    from flag_gems.patches.protenix import use_protenix_fp32

    original = primitives._local_attention
    q, k, v = torch.randn(3, 2, 3, length, 16, device="cuda")
    windows = (length + 15) // 16
    bias = torch.randn(1, windows, 16, 48, 3, device=q.device).permute(0, 4, 1, 2, 3)
    args = dict(
        q=q, k=k, v=v, n_queries=16, n_keys=48, trunked_attn_bias=bias, chunk_size=3
    )
    ref = original(**args)
    with use_protenix_fp32(max_local_score_bytes=0) as calls:
        torch.testing.assert_close(primitives._local_attention(**args), ref)
        assert not calls["local_attention_bias"]
    with use_protenix_fp32() as calls:
        out = primitives._local_attention(**args)
        assert calls["local_attention_bias"] == 1
        for changes in (
            dict(chunk_size=None),
            dict(inf=1e6),
            dict(trunked_attn_bias=None),
        ):
            actual = primitives._local_attention(**{**args, **changes})
            torch.testing.assert_close(actual, original(**{**args, **changes}))
            assert calls["local_attention_bias"] == 1
    assert primitives._local_attention is original
    torch.testing.assert_close(out, ref, rtol=2e-5, atol=5e-6)


@pytest.mark.parametrize("complete", [True, False])
def test_checkpoint_initialization(monkeypatch, complete):
    inference = pytest.importorskip("runner.inference")
    primitives = pytest.importorskip("protenix.model.modules.primitives")
    from flag_gems.patches.protenix_checkpoint import inference_checkpoint

    calls = []

    def initialize(x, scale=1.0, fan="fan_in"):
        calls.append(x.numel())
        with torch.no_grad():
            x.fill_(27.0)

    class Runner:
        def __init__(self):
            self.init_model()
            self.load_checkpoint()

        def init_model(self):
            self.model = torch.nn.Linear(3, 5)
            primitives.trunc_normal_init_(self.model.weight)

        def load_checkpoint(self):
            state = {"bias": torch.ones(5)}
            if complete:
                state["weight"] = torch.full((5, 3), 4.0)
            self.model.load_state_dict(state, strict=False)

    monkeypatch.setattr(primitives, "trunc_normal_init_", initialize)
    monkeypatch.setattr(inference, "InferenceRunner", Runner)
    with inference_checkpoint():
        model = Runner().model
    assert calls == ([] if complete else [15])
    assert primitives.trunc_normal_init_ is initialize
    assert torch.all(model.weight == (4.0 if complete else 27.0))
    assert torch.all(model.bias == 1)


@pytest.mark.parametrize(
    "action,loads",
    [("zero", 1), ("before", 2), ("changed", 2), ("another", 2), ("buffer", 2)],
)
def test_checkpoint_explicit_zero(monkeypatch, action, loads):
    inference = pytest.importorskip("runner.inference")
    primitives = pytest.importorskip("protenix.model.modules.primitives")
    from flag_gems.patches.protenix_checkpoint import inference_checkpoint

    original_zero = torch.nn.init.zeros_
    restored = []

    def initialize(tensor, **kwargs):
        with torch.no_grad():
            tensor.fill_(17.0)

    class Runner:
        def __init__(self):
            self.init_model()
            self.load_checkpoint()

        def init_model(self):
            self.model = torch.nn.Linear(3, 5)
            weight = self.model.weight
            if action == "before":
                torch.nn.init.zeros_(weight)
            primitives.trunc_normal_init_(weight)
            if action in ("zero", "changed", "another", "buffer"):
                torch.nn.init.zeros_(weight)
            if action == "changed":
                with torch.no_grad():
                    weight[0, 0] = 1
            if action == "buffer":
                self.model.register_buffer("extra", torch.zeros(1))

        def load_checkpoint(self):
            restored.append(1)
            state = {} if action == "another" else {"bias": torch.ones(5)}
            self.model.load_state_dict(state, strict=False)

    monkeypatch.setattr(inference, "InferenceRunner", Runner)
    monkeypatch.setattr(primitives, "trunc_normal_init_", initialize)
    with inference_checkpoint():
        model = Runner().model
    assert torch.nn.init.zeros_ is original_zero
    assert len(restored) == loads
    expected = torch.full_like(model.weight, 17 if action == "before" else 0)
    if action == "changed":
        expected[0, 0] = 1
    torch.testing.assert_close(model.weight, expected, atol=0, rtol=0)
