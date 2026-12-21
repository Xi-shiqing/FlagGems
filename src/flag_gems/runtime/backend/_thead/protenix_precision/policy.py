from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from . import compensated_scatter, split_bf16_mm, tail_mm


@contextmanager
def precision_ops(candidate=False):
    """Enable the validated policy, or the opt-in prefix correction trial."""
    if not torch.is_inference_mode_enabled():
        raise RuntimeError("Use torch.inference_mode() for the PPU precision policy")
    if candidate:
        from .prefixmodel20 import install
    with ExitStack() as stack:
        base = stack.enter_context(tail_mm.install())
        stack.enter_context(compensated_scatter.install())
        stack.enter_context(split_bf16_mm.install())
        from collections import Counter

        from flag_gems.fused import protenix as backend

        from .weight_flush_norm import forward

        saved_norm = backend.protenix_layer_norm
        extra = Counter()

        def norm(x, shape, weight, bias, eps):
            n = x.shape[-1] if x.ndim else 0
            if not (
                x.is_cuda
                and x.is_contiguous()
                and x.dtype == torch.float32
                and x.ndim >= 1
                and tuple(shape) == (n,)
                and x.numel() < 2**31
                and 0 < n <= 2048
                and not torch.is_grad_enabled()
                and all(
                    t is None
                    or (
                        t.is_contiguous()
                        and t.numel() == n
                        and t.device == x.device
                        and t.dtype == torch.float32
                        and not t.is_neg()
                    )
                    for t in (weight, bias)
                )
            ):
                return saved_norm(x, shape, weight, bias, eps)
            extra[n] += 1
            return forward(x, weight, bias, eps, mode=4)

        stack.enter_context(patch.object(backend, "protenix_layer_norm", norm))
        from .long_grid_dispatch import install as long_products

        stack.enter_context(long_products())
        from collections import deque

        from .scatter_parityfree13 import install as slot_order

        vetoes = deque(maxlen=1)
        stack.enter_context(slot_order(vetoes))
        from .short_reduce_only import install as short_inner

        stack.enter_context(short_inner())
        from .short_reduction_family import install as compact_products

        stack.enter_context(compact_products())
        from .bf_only_norm import install as add_0

        stack.enter_context(add_0())
        from .expanding_big13 import install as install_candidate

        stack.enter_context(install_candidate())
        from .interleaved_panel_product import install as panel_product

        stack.enter_context(panel_product())
        from .strided_affine_norm import install as view_candidate

        stack.enter_context(view_candidate())
        from .square_big13 import install as square_operator

        stack.enter_context(square_operator())
        from .triangle_strider13 import install as fixed_attention

        routes = Counter()
        stack.enter_context(fixed_attention(routes))
        from .small_column_projection import install as install_narrow

        stack.enter_context(install_narrow())
        from .uniform_feature_epilogue import install as install_candidate

        stack.enter_context(install_candidate())
        from .fast_grouped_attention import install as install_candidate

        stack.enter_context(install_candidate())
        from .bf16_silu_gradual import install as install_candidate

        stack.enter_context(install_candidate())
        from .spatial_kernel_alias import install as install_candidate

        stack.enter_context(install_candidate())
        from .interleaved_even_reduce import install as install_candidate

        stack.enter_context(install_candidate())
        from . import aligned_contracting_projection as contracting
        from . import expand_channel12
        from . import gate_slab18 as gated
        from . import (
            incoming_rz13,
            independent_contract12,
            outgoing_rz13,
            short_heads12,
            single_workspace12,
            square_channel12,
        )
        from . import triangle_power_dispatch as triangle

        for k in (
            triangle,
            gated,
            contracting,
            outgoing_rz13,
            incoming_rz13,
            short_heads12,
            square_channel12,
            expand_channel12,
            independent_contract12,
            single_workspace12,
        ):
            stack.enter_context(k.install())
        from . import long_rz13

        stack.enter_context(long_rz13.install())
        from . import interval_long_mm, tile_long13

        stack.enter_context(
            patch.object(interval_long_mm, "_multiply", tile_long13._multiply)
        )
        from . import fulltile_screen13, layout_bmm

        stack.enter_context(
            patch.object(layout_bmm, "_screen", fulltile_screen13._screen)
        )
        from . import interval_mm_dispatch, long_grid_dispatch, packed_long13

        for module in (
            interval_mm_dispatch,
            long_grid_dispatch,
            independent_contract12,
        ):
            stack.enter_context(patch.object(module, "compute", packed_long13.compute))
        from . import guarded_volume19

        stack.enter_context(guarded_volume19.install(words=32, lanes=16))
        from . import fastcells19

        stack.enter_context(fastcells19.install(all_shapes=True))

        if candidate:
            install(stack, None)
        yield base
