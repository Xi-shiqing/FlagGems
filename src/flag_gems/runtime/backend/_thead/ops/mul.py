"""Dense equal-shape multiplication on T-Head PPU."""
from flag_gems.ops.mul import mul as generic_mul

from .dense_binary import try_dense_binary


def try_dense_mul(a, b):
    return try_dense_binary(a, b, add=False)


def mul(A, B, *, out=None):
    if out is None:
        result = try_dense_mul(A, B)
        if result is not None:
            return result
    return generic_mul(A, B, out=out)
