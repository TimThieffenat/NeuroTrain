import numpy as np
import pytest


@pytest.fixture(autouse=True)
def fixed_numpy_seed() -> None:
    """Reset NumPy's global RNG before each test for reproducibility."""
    np.random.seed(12345)
