"""One layout-based route, with no access to model fitting or evaluation records."""

from unittest.mock import patch

from . import fanout20, gatecoat20, tiletri20


def bind(st, keys="CHPSGTVDQ", floating=""):
    st.enter_context(patch.object(fanout20, "longtri20", tiletri20))
    return gatecoat20.bind(st, keys, floating)
