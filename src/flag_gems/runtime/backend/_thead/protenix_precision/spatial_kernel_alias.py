"""Attach the spatial softmax to the active FlagGems backend module, including vendor aliases."""

import sys
from collections import Counter
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

from . import spatial_softmax_dispatch
from .spatial_softmax_dispatch import SpatialKernel
from .spatial_vector_forward import compute


@contextmanager
def install():
    paths = (
        "flag_gems.ops.softmax",
        "flag_gems.runtime.backend._thead.ops.softmax_fp32",
    )
    modules = {import_module(p) for p in paths}
    for mod in tuple(sys.modules.values()):
        name = str(getattr(mod, "__file__", ""))
        if name.endswith(("/_thead/ops/softmax_fp32.py", "/flag_gems/ops/softmax.py")):
            modules.add(mod)
    calls = Counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(spatial_softmax_dispatch, "compute", compute))
        for mod in modules:
            old = getattr(mod, "softmax_kernel_non_inner", None)
            if old is not None:
                stack.enter_context(
                    patch.object(
                        mod, "softmax_kernel_non_inner", SpatialKernel(old, calls)
                    )
                )
        yield calls
