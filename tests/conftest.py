"""Shared pytest fixtures.

Tests import the installed package (``pip install -e .[dev]``), which keeps the
source layout honest: nothing here reaches into ``src/`` by path.
"""
from __future__ import annotations

import pytest

from multi_crane_rl import default_config


@pytest.fixture(scope="session")
def cfg() -> dict:
    """The packaged Stage-1 configuration (3 cranes / 24 lifts)."""
    return default_config()


@pytest.fixture(scope="session")
def tiny_cfg() -> dict:
    """A cheap 2 cranes / 6 lifts configuration for behavioural tests."""
    cfg = default_config()
    cfg.update({"num_cranes": 2, "num_lifts": 6, "max_steps": 60, "candidate_k": 3})
    return cfg
