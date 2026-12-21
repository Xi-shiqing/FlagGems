from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch


@contextmanager
def install():
    with ExitStack() as stack:
        from collections import Counter

        from flag_gems.fused import protenix

        from .delta_norm import forward

        extra = Counter()
        saved_bf = protenix._affine_rows

        def norm_bf(x, weight, bias, eps, tile=None):
            n = x.size(-1) if x.ndim else 0
            valid = (
                tile is None
                and x.ndim >= 1
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and x.is_contiguous()
                and not x.is_neg()
                and not torch.is_grad_enabled()
                and x.numel() < 2**31
                and 0 < n <= 2048
                and all(
                    t is None
                    or (
                        t.is_contiguous()
                        and t.numel() == n
                        and t.device == x.device
                        and t.dtype in (torch.float32, torch.bfloat16)
                        and not t.is_neg()
                    )
                    for t in (weight, bias)
                )
            )
            if not valid:
                return saved_bf(x, weight, bias, eps, tile)
            extra["bf16." + str(n)] += 1
            return forward(x, weight, bias, eps, mode=4)

        stack.enter_context(patch.object(protenix, "_affine_rows", norm_bf))
        yield extra
