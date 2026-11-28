import numpy as np
import pytest

from ftquad.params import QuadParams


@pytest.fixture(scope="session")
def params() -> QuadParams:
    return QuadParams()


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)
