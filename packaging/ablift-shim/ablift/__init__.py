"""Deprecated name for abwise."""

import warnings

warnings.warn(
    "ablift is now abwise; import abwise instead. The ablift name will be removed in 2.0.",
    DeprecationWarning,
    stacklevel=2,
)

from abwise import *  # noqa: E402, F401, F403
