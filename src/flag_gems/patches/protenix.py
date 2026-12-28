"""Scoped T-Head inference integration for Protenix's Torch triangle path."""

from contextlib import contextmanager
from functools import wraps

import torch

import flag_gems


@contextmanager
def use_protenix_fp32(*, max_local_score_bytes=32 << 20):
    """Use scoped FlagGems kernels with native PPU GEMMs in a single inference process.

    Local atom attention can batch windows if the full FP32 score tensor fits
    max_local_score_bytes. Set zero to preserve the original chunking. This
    limit is for scores only, not the entire SDPA workspace.

    Enter instead of registering all ATen operators. The Protenix module bindings
    are process-wide until exit. Do not overlap contexts or use concurrent models.
    """
    if flag_gems.vendor_name != "thead":
        raise RuntimeError("use_protenix_fp32 requires the T-Head backend")
    if getattr(flag_gems, "current_work_registrar", None) is not None:
        raise RuntimeError(
            "Enter use_protenix_fp32 without other FlagGems registrations"
        )

    from protenix.model.modules import primitives
    from protenix.model.triangular import layers

    from flag_gems.runtime.backend._thead.fused.local_attention_bias import (
        try_local_attention_bias,
    )
    from flag_gems.runtime.backend._thead.fused.pair_bias_softmax import (
        try_pair_bias_softmax_,
    )
    from flag_gems.runtime.backend._thead.ops.native_layer_norm import (
        try_narrow_inference_norm,
    )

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
            or query.dtype != torch.float32
            or not isinstance(biases, (list, tuple))
            or len(biases) != 2
        ):
            return attention(query, key, value, biases)

        # Keep the model's two matmuls on the native dispatch path. The
        # intermediate is private to this invocation and safe to consume.
        scores = torch.matmul(query, key.transpose(-1, -2))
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

    primitives._local_attention = local_attention
    layers._attention = attend
    layers.OpenFoldLayerNorm.forward = normalize
    try:
        yield counts
    finally:
        primitives._local_attention = local
        layers.OpenFoldLayerNorm.forward = norm
        layers._attention = attention
