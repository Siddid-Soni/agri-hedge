from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from agri_hedge.config import COMMODITIES  # noqa: E402
from agri_hedge.data.fetch_weather import synthetic_weather  # noqa: E402
from agri_hedge.data.ingest_prices import to_daily_panel, validate_long  # noqa: E402


@pytest.fixture(scope="session")
def small_weather() -> pd.DataFrame:
    return synthetic_weather("2014-01-01", "2016-12-31", seed=3)


@pytest.fixture(scope="session")
def small_prices(small_weather):
    from generate_sample_data import simulate_prices

    long = simulate_prices(small_weather, seed=11).drop(columns="_regime")
    return to_daily_panel(validate_long(long))


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


__all__ = ["COMMODITIES"]
