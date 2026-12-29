"""Test-only marker for the behavior of old jaxlib versions."""

import jaxlib
import pytest

_VERSION = tuple(int(v) for v in jaxlib.__version__.split(".")[:3])

# XLA on CPU holds another copy of the matrix there, which doesn't change the results.
# Python 3.11 only has jaxlib up to 0.10.2.
needs_new_jaxlib_memory = pytest.mark.skipif(
    _VERSION < (0, 12, 2), reason="jaxlib before 0.12.2 needs more temporary memory"
)
