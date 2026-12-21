"""Do not change even-K projections, which may use low-precision split buffers."""

from . import payload19
from .aspect19 import original


def choose(m, n, k):
    if k % 2 == 0:
        return original(m, n, k)
    return payload19.choose(m, n, k)
