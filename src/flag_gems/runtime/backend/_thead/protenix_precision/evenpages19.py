"""Use a three-tile partition only when K can be split with no internal padding."""

from . import onepiece19
from .aspect19 import original


def choose(m, n, k):
    proposed = onepiece19.choose(m, n, k)
    if proposed == 3 * 32:
        return proposed
    return original(m, n, k)
