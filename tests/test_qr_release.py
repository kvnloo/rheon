"""A projection owns the feature map and scores, not the entire input."""
from __future__ import annotations

import gc
import sys
import weakref

import numpy as np
import pytest
from scipy import sparse

from rheon.geometry import project


@pytest.mark.skipif(sys.implementation.name != "cpython", reason="Requires reference counting")
@pytest.mark.parametrize("shape", [(321, 11), (11, 321)])
@pytest.mark.parametrize("compressed", [False, True])
def test_projection_releases_its_input(shape, compressed):
    data = np.random.default_rng(42).normal(size=shape)
    if compressed:
        data = sparse.csr_matrix(data)
    original = weakref.ref(data)
    saved = gc.isenabled()
    try:
        # An unreachable reference cycle might otherwise be freed on the
        # next allocation or not until long after a second fit has begun.
        gc.disable()
        frame = project(data)
        del data
        axes = weakref.ref(frame.axes)
        assert len(frame.scores) == shape[0]
        del frame
        assert (original() is None, axes() is None) == (True, True)
    finally:
        if saved:
            gc.enable()
