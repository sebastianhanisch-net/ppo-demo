"""Gemeinsames für die Tests: Projektordner importierbar, die beiden Raster als Fixtures."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ppo_scenario import Raster  # noqa: E402


@pytest.fixture(scope="session")
def klein():
    return Raster(3, 4)


@pytest.fixture(scope="session")
def gross():
    return Raster(4, 8)
