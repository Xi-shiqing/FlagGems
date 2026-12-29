"""Scoped T-Head inference integration for Protenix's Torch triangle path."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch


@contextmanager
def use_protenix_fp32(*, max_local_score_bytes=32 << 20):
    """Use scoped FlagGems kernels with native PPU GEMMs in a single inference process.

    Local atom attention can batch windows if the full FP32 score tensor fits
    max_local_score_bytes. Set zero to preserve the original chunking. This
    limit is for scores only, not the entire SDPA workspace.

    Enter instead of registering all ATen operators. The Protenix module bindings
    are process-wide until exit. Do not overlap contexts or use concurrent models.
    """
    with _inference_kernels(max_local_score_bytes, half=False) as calls:
        yield calls


@contextmanager
def use_protenix_fp16(*, max_local_score_bytes=32 << 20, preserve_native_math=False):
    """Enable scoped FP16 inference with native PPU matrix multiplication.

    The triangle products write FP32 results directly into normalization.
    The single transition and ordered atom means avoid FP16 overflow and
    atomic summation noise. The FP16 attention path preserves both bias
    additions and the native softmax. Use one inference runner per process.

    For inputs known to produce finite native FP16 outputs, set
    preserve_native_math=True to keep the original precision and reductions
    while enabling attention fusion. This disables overflow recovery.
    """
    with _inference_kernels(
        max_local_score_bytes, half=True, preserve_native_math=preserve_native_math
    ) as calls:
        yield calls


@contextmanager
def _inference_kernels(
    max_local_score_bytes, *, half, load=None, preserve_native_math=False
):
    if preserve_native_math and not half:
        raise ValueError("preserve_native_math is only available for FP16 inference")

    from protenix.model.modules import primitives
    from protenix.model.triangular import layers

    if load is None:
        import flag_gems

        name = "use_protenix_fp16" if half else "use_protenix_fp32"
        if flag_gems.vendor_name != "thead":
            raise RuntimeError(f"{name} requires the T-Head backend")
        if getattr(flag_gems, "current_work_registrar", None) is not None:
            raise RuntimeError(f"Enter {name} without other FlagGems registrations")

        from flag_gems.runtime.backend._thead.fused import (
            local_attention_bias,
            pair_bias_softmax,
        )

        if half and not preserve_native_math:
            from flag_gems.patches import protenix_fp16
            from flag_gems.runtime.backend._thead.fused import triangle_layout
        elif not half:
            from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
                try_narrow_inference_norm,
            )
    else:
        # The single-process PPU CLI can load these same files directly
        # without importing the package-wide ATen registry at startup.
        if not half:
            raise ValueError("The standalone loader is only for PPU FP16 inference")
        fused = "runtime/backend/_thead/fused/"
        local_attention_bias = load(fused + "local_attention_bias")
        pair_bias_softmax = load(fused + "pair_bias_softmax")
        if not preserve_native_math:
            triangle_layout = load(fused + "triangle_layout")
            protenix_fp16 = load("patches/protenix_fp16")

    try_local_attention_bias = local_attention_bias.try_local_attention_bias
    try_half_pair_bias_ = pair_bias_softmax.try_half_pair_bias_
    try_pair_bias_softmax_ = pair_bias_softmax.try_pair_bias_softmax_
    attention = layers._attention
    norm = layers.OpenFoldLayerNorm.forward
    local = primitives._local_attention
    counts = {"pair_bias_softmax": 0, "narrow_layer_norm": 0, "local_attention_bias": 0}

    @wraps(attention)
    def attend(query, key, value, biases):
        if (
            torch.is_grad_enabled()
            or query.ndim != 4
            or not query.is_cuda
            or (
                query.dtype != torch.float32
                and not (
                    half
                    and query.dtype == torch.float16
                    and query.dtype == key.dtype == value.dtype
                    and torch.is_autocast_enabled()
                    and torch.get_autocast_dtype("cuda") == torch.float16
                )
            )
            or not isinstance(biases, (list, tuple))
            or len(biases) != 2
        ):
            return attention(query, key, value, biases)

        # Keep the model's two matmuls on the native dispatch path. The
        # intermediate is private to this invocation and safe to consume.
        scores = torch.matmul(query, key.transpose(-1, -2))
        if half and scores.dtype == torch.float16:
            if try_half_pair_bias_(scores, biases[0], biases[1]) is None:
                for bias in biases:
                    scores += bias
            else:
                counts["half_pair_bias"] += 1
            # Release the logits before autocast converts probabilities for PV.
            scores = layers.softmax_no_cast(scores, -1)
            return torch.matmul(scores, value)
        probabilities = try_pair_bias_softmax_(scores, biases[0], biases[1])
        if probabilities is None:
            for bias in biases:
                scores += bias
            probabilities = layers.softmax_no_cast(scores, -1)
        else:
            counts["pair_bias_softmax"] += 1
        return torch.matmul(probabilities, value)

    @wraps(norm)
    def normalize(self, x):
        if (
            self.c_in[0] <= 64
            and not self.training
            and x.numel() >= 16384 * self.c_in[0]
        ):
            result = try_narrow_inference_norm(
                x, self.c_in, self.weight, self.bias, self.eps
            )
            if result is not None:
                counts["narrow_layer_norm"] += 1
                return result
        return norm(self, x)

    @wraps(local)
    def local_attention(
        q,
        k,
        v,
        n_queries,
        n_keys,
        attn_bias=None,
        trunked_attn_bias=None,
        inf=1e10,
        use_efficient_implementation=True,
        inplace_safe=False,
        chunk_size=None,
    ):
        # Combining small SDPA calls avoids unrolling the same windows on the host.
        # Only the standard per-head atom bias can be shared over samples.
        bias = None
        if (
            chunk_size is not None
            and chunk_size > 0
            and max_local_score_bytes > 0
            and attn_bias is None
            and inf == 1e10
            and use_efficient_implementation
            and not torch.is_grad_enabled()
            and q.ndim == 4
            and q.is_cuda
            and type(trunked_attn_bias) is torch.Tensor
            and trunked_attn_bias.ndim == 5
            and trunked_attn_bias.size(1) == q.size(1)
            and trunked_attn_bias.device == q.device
            and 0 < q.size(0) * trunked_attn_bias.numel() * 4 <= max_local_score_bytes
            and 0 < q.size(-1) <= n_keys
            and all(
                type(t) is torch.Tensor
                and t.dtype == torch.float32
                and t.device == q.device
                and t.shape == q.shape
                for t in (q, k, v)
            )
        ):
            bias = try_local_attention_bias(
                trunked_attn_bias, q.size(-2), n_queries, n_keys
            )
        if bias is None:
            return local(
                q,
                k,
                v,
                n_queries,
                n_keys,
                attn_bias,
                trunked_attn_bias,
                inf,
                use_efficient_implementation,
                inplace_safe,
                chunk_size,
            )
        queries, kv, pad = primitives.rearrange_qk_to_dense_trunk(
            q, [k, v], -2, [-2, -2], n_queries, n_keys, compute_mask=False
        )
        result = primitives._attention(
            q=queries,
            k=kv[0],
            v=kv[1],
            attn_bias=bias,
            use_efficient_implementation=True,
            inplace_safe=inplace_safe,
        )
        counts["local_attention_bias"] += 1
        result = result.flatten(-3, -2)
        return result[..., : -pad["q_pad"], :] if pad["q_pad"] else result

    with ExitStack() as stack:
        if preserve_native_math:
            counts.update(
                wide_bmm=0,
                single_fp32=0,
                ordered_mean=0,
                triangle_layout=0,
                msa_fp32_chunks=0,
                half_pair_bias=0,
            )
        elif half:
            precision = protenix_fp16._fp16_precision(
                layout=triangle_layout.try_triangle_layout
            )
            counters = stack.enter_context(precision)
            counters.update(counts, half_pair_bias=0)
            counts = counters
        else:
            stack.enter_context(
                patch.object(layers.OpenFoldLayerNorm, "forward", normalize)
            )
        stack.enter_context(
            patch.object(primitives, "_local_attention", local_attention)
        )
        stack.enter_context(patch.object(layers, "_attention", attend))
        yield counts
