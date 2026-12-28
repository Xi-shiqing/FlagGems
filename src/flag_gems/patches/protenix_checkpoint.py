"""Reduce CPU work when the Protenix CLI restores an inference checkpoint."""

from contextlib import contextmanager
from functools import wraps
from unittest.mock import patch

import numpy as np
import torch


@contextmanager
def inference_checkpoint():
    """Skip temporary SciPy draws only for models fully restored from disk.

    The inference runner constructs its model immediately before loading its
    checkpoint. Training and subsequent runner operations use the original
    initializers. The CLI seeds each prediction after constructing the runner.
    """
    from protenix.model.modules import primitives
    from protenix.model.triangular import layers
    from runner.inference import InferenceRunner

    initialize = InferenceRunner.__init__
    init_model = InferenceRunner.init_model
    load_checkpoint = InferenceRunner.load_checkpoint

    def keep_linear_defaults(weights, scale=1.0, fan="fan_in"):
        # nn.Linear has already allocated and initialized this parameter.
        return None

    @wraps(initialize)
    def build(self, *args, **kwargs):
        rng = None

        @wraps(init_model)
        def allocate(runner):
            nonlocal rng
            rng = torch.random.get_rng_state(), np.random.get_state()
            with (
                patch.object(layers, "trunc_normal_init_", keep_linear_defaults),
                patch.object(primitives, "trunc_normal_init_", keep_linear_defaults),
            ):
                return init_model(runner)

        @wraps(load_checkpoint)
        def restore(runner):
            if rng is None:
                return load_checkpoint(runner)
            complete = False

            def check(module, incompatible):
                nonlocal complete
                complete = not incompatible.missing_keys

            hook = runner.model.register_load_state_dict_post_hook(check)
            try:
                result = load_checkpoint(runner)
            finally:
                hook.remove()
            if complete:
                return result
            # Non-strict checkpoints may depend on the original initializers.
            torch.random.set_rng_state(rng[0])
            np.random.set_state(rng[1])
            init_model(runner)
            return load_checkpoint(runner)

        with (
            patch.object(InferenceRunner, "init_model", allocate),
            patch.object(InferenceRunner, "load_checkpoint", restore),
        ):
            initialize(self, *args, **kwargs)

    with patch.object(InferenceRunner, "__init__", build):
        yield
