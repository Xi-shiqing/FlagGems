"""Register the compiled in-place addition for the lifetime of the FlagGems context."""

from importlib.util import find_spec


def register_inplace_add(lib):
    if find_spec(__package__ + "._thead_inplace_add") is not None:
        from . import _thead_inplace_add

        lib._registration_handles.append(_thead_inplace_add.Registration())
