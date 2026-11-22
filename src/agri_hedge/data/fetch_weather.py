"""Open-Meteo ERA5 archive client with a Parquet cache.

Fetches daily reanalysis weather for the Bengaluru/Kolar vegetable belt. No API key is needed.
Requests are chunked by year, retried with exponential back-off, and cached to
``data/cache/weather.parquet``. If the network is unavailable *and* no cache exists, a clearly
tagged synthetic climatology is returned so the rest of the pipeline can still run offline.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from agri_hedge.config import (
    LATITUDE,
    LONGITUDE,
    WEATHER_END,
    WEATHER_START,
    WEATHER_VARIABLES,
    get_settings,
)

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


class WeatherFetchError(RuntimeError):
    """Raised when the archive API cannot be reached after all retries."""


def _request_chunk(
    start: str,
    end: str,
    latitude: float,
    longitude: float,
    retries: int = 4,
    backoff: float = 2.0,
    timeout: float = 60.0,
    session: requests.Session | None = None,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start,
        "end_date": end,
        "daily": ",".join(WEATHER_VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": "era5",
    }
    http = session or requests.Session()
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = http.get(ARCHIVE_URL, params=params, timeout=timeout)
            if resp.status_code == 429 or resp.status_code >= 500:
                raise WeatherFetchError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            payload = resp.json()
            daily = payload["daily"]
            frame = pd.DataFrame(daily)
            frame["date"] = pd.to_datetime(frame.pop("time"))
            return frame.set_index("date")
        except (requests.RequestException, WeatherFetchError, KeyError, ValueError) as err:
            last_err = err
            wait = backoff ** (attempt - 1)
            logger.warning(
                "Open-Meteo request %s..%s failed (attempt %d/%d): %s; retrying in %.1fs",
                start, end, attempt, retries, err, wait,
            )
            if attempt < retries:
                time.sleep(wait)
    raise WeatherFetchError(f"Open-Meteo archive unreachable for {start}..{end}: {last_err}")


def fetch_weather(
    start: str = WEATHER_START,
    end: str = WEATHER_END,
    latitude: float = LATITUDE,
    longitude: float = LONGITUDE,
    retries: int = 4,
) -> pd.DataFrame:
    """Download daily ERA5 weather, chunked by calendar year."""
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    chunks = []
    with requests.Session() as session:
        for year in years:
            c_start = max(pd.Timestamp(start), pd.Timestamp(f"{year}-01-01")).date().isoformat()
            c_end = min(pd.Timestamp(end), pd.Timestamp(f"{year}-12-31")).date().isoformat()
            logger.info("Fetching ERA5 weather %s..%s", c_start, c_end)
            chunks.append(
                _request_chunk(c_start, c_end, latitude, longitude, retries, session=session)
            )
    frame = pd.concat(chunks).sort_index()
    frame = frame[~frame.index.duplicated(keep="first")]
    frame = frame[list(WEATHER_VARIABLES)].astype("float64")
    full_index = pd.date_range(start, end, freq="D", name="date")
    frame = frame.reindex(full_index)
    # Rare archive gaps: forward-fill only (past -> future), never backward.
    frame = frame.ffill()
    frame.attrs["weather_source"] = "open_meteo_era5"
    return frame


def synthetic_weather(start: str = WEATHER_START, end: str = WEATHER_END, seed: int = 7) -> pd.DataFrame:
    """Offline fallback: a Bengaluru-like monsoon climatology with AR(1) anomalies."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, end, freq="D", name="date")
    doy = idx.dayofyear.to_numpy()
    n = len(idx)
    ang = 2 * np.pi * doy / 365.25
    # SW monsoon Jun-Sep, NE monsoon Oct-Nov.
    monsoon = np.exp(-0.5 * ((doy - 240) / 45) ** 2) + 0.6 * np.exp(-0.5 * ((doy - 290) / 20) ** 2)
    wet_prob = 0.05 + 0.55 * monsoon
    rain = np.where(rng.random(n) < wet_prob, rng.gamma(0.8, 9.0, n) * (1 + monsoon), 0.0)
    anom = np.zeros(n)
    for i in range(1, n):
        anom[i] = 0.85 * anom[i - 1] + rng.normal(0, 0.6)
    temp = 24.0 + 3.0 * np.sin(ang - 1.2) - 1.5 * monsoon + anom
    soil = np.clip(0.18 + 0.02 * pd.Series(rain).rolling(10, min_periods=1).mean().to_numpy(), 0.1, 0.45)
    et0 = np.clip(4.0 + 1.2 * np.sin(ang - 1.0) - 1.0 * monsoon + 0.2 * anom, 1.0, None)
    vpd = np.clip(1.6 + 0.8 * np.sin(ang - 1.0) - 0.9 * monsoon + 0.15 * anom, 0.1, None)
    frame = pd.DataFrame(
        {
            "temperature_2m_mean": temp,
            "precipitation_sum": rain,
            "soil_moisture_0_to_7cm_mean": soil,
            "et0_fao_evapotranspiration": et0,
            "vapour_pressure_deficit_max": vpd,
        },
        index=idx,
    )
    frame.attrs["weather_source"] = "synthetic_fallback"
    return frame


def load_weather(
    cache_path: Path | None = None,
    refresh: bool = False,
    allow_synthetic: bool = True,
) -> pd.DataFrame:
    """Return cached weather, fetching (and caching) it on first use."""
    cache_path = cache_path or get_settings().weather_cache_path
    if cache_path.exists() and not refresh:
        frame = pd.read_parquet(cache_path)
        frame.index = pd.DatetimeIndex(frame.index, name="date")
        frame.attrs["weather_source"] = "open_meteo_era5"
        logger.info("Loaded weather cache %s (%d rows)", cache_path, len(frame))
        return frame
    try:
        frame = fetch_weather()
    except WeatherFetchError as err:
        if not allow_synthetic:
            raise
        logger.error("%s -- falling back to synthetic climatology (NOT cached).", err)
        return synthetic_weather()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache_path)
    logger.info("Cached %d weather rows to %s", len(frame), cache_path)
    return frame


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    df = load_weather(refresh=True, allow_synthetic=False)
    print(df.describe().T)
