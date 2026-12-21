"""Keep normalized probabilities wide up to the TF32 value product for interleaved heads."""

from contextlib import contextmanager
from unittest.mock import patch

from . import normalized_value_product as product
from . import wide_probability_v2 as wide


def packed_heads(t):
    # A row contains all heads, with the channels of a single head contiguous.
    h, _, d = t.shape[-3:]
    return t.stride(-1) == 1 and t.stride(-3) == d and t.stride(-2) == h * d


@contextmanager
def install():
    original = wide.eligible

    def eligible(q, k, v, mask, drop, causal, scale, gqa):
        return (
            scale == 1.0
            and original(q, k, v, mask, drop, causal, scale, gqa)
            and all(packed_heads(t) for t in (q, k, v))
        )

    with patch.object(wide, "eligible", eligible), product.install() as calls:
        yield calls
