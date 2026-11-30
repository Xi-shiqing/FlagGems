"""Dense equal-shape addition on T-Head PPU."""
from flag_gems.ops.add import add as generic_add

from .dense_binary import try_dense_binary


def try_dense_add(a, b):
    return try_dense_binary(a, b, add=True)


def add(A, B, *, alpha=1):
    if type(alpha) in (int, float) and alpha == 1:
        out = try_dense_add(A, B)
        if out is not None:
            return out
    return generic_add(A, B, alpha=alpha)
