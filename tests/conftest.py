"""
Shared pytest support.
"""

import numpy as np
import pytest

pytest_plugins = ["flucs.testing.pytest_plugin"]

################################################################################
# Fixtures
################################################################################


@pytest.fixture
def tolerance(precision):
    """
    Machine epsilon for the selected precision.
    """
    dtype = np.float32 if precision == "single" else np.float64
    return np.finfo(dtype).eps
