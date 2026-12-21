"""Shared pytest configuration: market-data marker and reduced slices of the April 2026 VIX/SPX quotes."""

import os

import pytest

from src.config import MARKET_DAY_APRIL, SPX_EXPIRIES_APRIL, VIX_EXPIRIES_APRIL
from src.market_setup import load_expiry_quotes


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs live option quotes (skipped without API keys)")


@pytest.fixture(scope="session")
def april_vix_quotes():
    """Cleaned quotes of the first two VIX expiries on the April snapshot (loaded once; the data loader caches them)."""
    if not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("MASSIVE_API_KEY is not set")
    return load_expiry_quotes("VIX", MARKET_DAY_APRIL, VIX_EXPIRIES_APRIL[:2], max_strike=60.0)


@pytest.fixture(scope="session")
def april_spx_quotes():
    """Cleaned quotes of the first SPX expiry on the April snapshot."""
    if not os.environ.get("MASSIVE_API_KEY"):
        pytest.skip("MASSIVE_API_KEY is not set")
    return load_expiry_quotes("SPX", MARKET_DAY_APRIL, SPX_EXPIRIES_APRIL[:1])
