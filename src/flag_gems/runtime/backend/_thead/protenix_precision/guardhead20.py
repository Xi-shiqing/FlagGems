"""Use the ordered BF16 math attention kernel only for long TF32 value products.

The short-head installer validates the mask, layout, and kernel dimensions.
A TF32 partial dot consumes groups of four products. Apply the same
FP32-to-BF16 accumulated roundoff screen as in the other dot products.
"""

from unittest.mock import patch

from . import packloop19
from .carrylimit20 import extra_check
from .fanout20 import bind as original_bind


def long_values(st):
    prior = packloop19.policy

    def select(q, v):
        if not extra_check(v.size(-2), 4):
            # The fast path in packloop19 invokes the original implementation.
            return 0, 1
        return prior(q, v)

    st.enter_context(patch.object(packloop19, "policy", select))


def bind(st, keys="CHSGTVDQ", floating=""):
    if "H" in keys:
        long_values(st)
    return original_bind(st, keys, floating)
