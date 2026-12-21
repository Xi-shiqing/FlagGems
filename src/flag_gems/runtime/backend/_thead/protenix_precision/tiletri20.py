"""Apply the sparse BF16 correction to complete square attention panels.

Leave streamed subpanels with a different number of rows and columns
on the installed implementation, which already handles partial tiles.
"""

from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

import torch

from . import bandshiftb19 as band
from .carrylimit20 import extra_check
from .mask_repair19b import repair


@contextmanager
def install():
    op = import_module("flag_gems.ops.triangle_attention")
    original = op._streaming_triangle_attention_forward_impl
    hits = Counter()

    def forward(q, k, v, bias1, bias2, *, precision, save_lse, scale=1.0):
        if (
            q.ndim != 5
            or q.shape[1] != q.shape[2]
            or not q.is_cuda
            or q.dtype != torch.bfloat16
            or q.shape[-1] != 32
            or not extra_check(q.shape[2], 8)
            or q.numel() >= 2**31
            or not (scale > 0.0)
            or save_lse
            or op._validate_precision(q, precision) != "none"
        ):
            return original(
                q,
                k,
                v,
                bias1,
                bias2,
                precision=precision,
                save_lse=save_lse,
                scale=scale,
            )
        err = op._bnshd_triangle_attention_support_error(q, k, v, bias1, bias2)
        if err is not None:
            raise ValueError(err)
        q, k, v, bias1, bias2 = (a.contiguous() for a in (q, k, v, bias1, bias2))
        x = (q, k, v, bias1, bias2, scale)
        out, flags = band.screen(*x, 4.0, 2.0, 8, 64, 4, 1)
        out = repair(*x, out, flags, 4)
        key = "inference_forward:" + "x".join(map(str, q.shape))
        op._PHYSICAL_FORWARD_CALLS += 1
        op._FORWARD_PRECISION_COUNTS["none"] = (
            op._FORWARD_PRECISION_COUNTS.get("none", 0) + 1
        )
        op._SHAPE_COUNTS[key] = op._SHAPE_COUNTS.get(key, 0) + 1
        hits[tuple(q.shape)] += 1
        return out, None

    with patch.object(op, "_streaming_triangle_attention_forward_impl", forward):
        yield hits
