"""Price ingestion: strict schema validation, daily calendar alignment and missing-price masks.

Accepted input (long format, one row per date x commodity [x market]):

    date | commodity | modal_price  [| market | min_price | max_price]

Common Agmarknet/Kaggle header spellings (``Arrival_Date``, ``Modal Price``, ``Modal_x0020_Price``,
...) are normalised automatically. Multiple markets on one day are aggregated by the median.

Missing days are *never* back-filled. ``filled`` is a forward-filled (past -> future) view used
for settlement and feature construction, and ``mask`` records which days were truly observed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from agri_hedge.config import COMMODITIES, ROOT_DIR, get_settings

logger = logging.getLogger(__name__)

REQUIRED = ("date", "commodity", "modal_price")
ALIASES = {
    "arrival_date": "date",
    "price_date": "date",
    "reported_date": "date",
    "modal_x0020_price": "modal_price",
    "modal_price_rs_quintal": "modal_price",
    "modal_price_(rs./quintal)": "modal_price",
    "modal": "modal_price",
    "commodity_name": "commodity",
}


class PriceSchemaError(ValueError):
    """Raised when the raw price file does not satisfy the expected schema."""


@dataclass
class PriceData:
    raw: pd.DataFrame  # wide, daily calendar, NaN where unobserved
    filled: pd.DataFrame  # forward-filled only (no backward fill)
    mask: pd.DataFrame  # True where the price was observed that day
    meta: dict = field(default_factory=dict)


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    def norm(col: str) -> str:
        key = re.sub(r"\s+", "_", str(col).strip().lower())
        return ALIASES.get(key, key)

    return df.rename(columns={c: norm(c) for c in df.columns})


def validate_long(df: pd.DataFrame, commodities: tuple[str, ...] = COMMODITIES) -> pd.DataFrame:
    df = _normalise_columns(df)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise PriceSchemaError(f"prices.csv missing required columns {missing}; got {list(df.columns)}")
    out = df[list(REQUIRED)].copy()
    try:
        out["date"] = pd.to_datetime(out["date"], dayfirst=False, format="mixed")
    except (ValueError, TypeError) as err:
        raise PriceSchemaError(f"unparseable dates in prices.csv: {err}") from err
    out["commodity"] = out["commodity"].astype(str).str.strip().str.title()
    out["modal_price"] = pd.to_numeric(out["modal_price"], errors="coerce")
    bad = out["modal_price"].isna() | (out["modal_price"] <= 0) | ~np.isfinite(out["modal_price"])
    if bad.any():
        logger.warning("Dropping %d rows with missing/non-positive modal_price", int(bad.sum()))
        out = out.loc[~bad]
    out = out.loc[out["commodity"].isin(commodities)]
    absent = sorted(set(commodities) - set(out["commodity"].unique()))
    if absent:
        raise PriceSchemaError(f"prices.csv has no rows for commodities {absent}")
    return out


def to_daily_panel(long: pd.DataFrame, commodities: tuple[str, ...] = COMMODITIES,
                   start: str | None = None, end: str | None = None) -> PriceData:
    wide = (
        long.groupby(["date", "commodity"])["modal_price"].median().unstack("commodity")
        .reindex(columns=list(commodities)).astype("float64")
    )
    start_ts = pd.Timestamp(start) if start else wide.index.min()
    end_ts = pd.Timestamp(end) if end else wide.index.max()
    calendar = pd.date_range(start_ts, end_ts, freq="D", name="date")
    raw = wide.reindex(calendar)
    raw.columns.name = None
    mask = raw.notna()
    filled = raw.ffill()  # past -> future only; leading NaNs intentionally remain NaN
    meta = {
        "n_days": len(calendar),
        "start": calendar[0].date().isoformat(),
        "end": calendar[-1].date().isoformat(),
        "observed_frac": {c: round(float(mask[c].mean()), 4) for c in commodities},
    }
    return PriceData(raw=raw, filled=filled, mask=mask, meta=meta)


def _invoke_sample_generator(path: Path) -> None:
    script = ROOT_DIR / "scripts" / "generate_sample_data.py"
    spec = importlib.util.spec_from_file_location("generate_sample_data", script)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"fallback generator not found at {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.generate(path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prices(path: Path | None = None, start: str | None = None, end: str | None = None,
                auto_generate: bool = True) -> PriceData:
    settings = get_settings()
    path = path or settings.raw_prices_path
    marker = path.with_suffix(".synthetic")
    if not path.exists():
        if not auto_generate:
            raise FileNotFoundError(path)
        logger.warning("%s not found -- generating synthetic fallback data", path)
        _invoke_sample_generator(path)
        marker.write_text(_sha256(path))
    data = to_daily_panel(validate_long(pd.read_csv(path)), start=start, end=end)
    # The marker stores the hash of the generated file, so dropping a real CSV in place of the
    # synthetic one is detected automatically.
    is_synthetic = marker.exists() and marker.read_text().strip() == _sha256(path)
    data.meta["data_source"] = "synthetic_fallback" if is_synthetic else "real_csv"
    data.meta["path"] = str(path)
    logger.info("Loaded prices (%s): %s", data.meta["data_source"], data.meta)
    return data
