"""Central configuration: paths, contract economics, model and calibration hyper-parameters.

Everything is overridable through environment variables (prefix ``AGRI_``) or a ``.env`` file,
except ``DATABASE_URL`` which keeps its conventional unprefixed name.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]

COMMODITIES: tuple[str, ...] = ("Tomato", "Onion", "Potato")
HORIZONS: tuple[int, ...] = (3, 7, 14)
QUANTILES: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90)
PRICE_LAGS: tuple[int, ...] = (1, 2, 3, 7, 14, 28)

# Bengaluru / Kolar belt (Karnataka) – major tomato/onion/potato supply region.
LATITUDE = 12.9716
LONGITUDE = 77.5946
WEATHER_START = "2010-01-01"
WEATHER_END = "2018-12-31"
WEATHER_VARIABLES: tuple[str, ...] = (
    "temperature_2m_mean",
    "precipitation_sum",
    "soil_moisture_0_to_7cm_mean",
    "et0_fao_evapotranspiration",
    "vapour_pressure_deficit_max",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AGRI_", env_file=".env", extra="ignore", protected_namespaces=()
    )

    data_dir: Path = ROOT_DIR / "data"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    database_url: str = Field(
        default=f"sqlite:///{ROOT_DIR / 'data' / 'agri_hedge.db'}",
        validation_alias="DATABASE_URL",
    )

    # --- contract economics (per-unit, expressed as fractions of spot unless stated) ---
    alpha: float = 0.20  # target miscoverage -> 80% PI built on the (q_0.10, q_0.90) grid knots
    spoilage_rate: float = 0.08  # c_spoil: fraction of the delivered lot lost to spoilage
    ops_cost_frac: float = 0.03  # c_ops as a fraction of spot price at quote time
    kappa: float = 25.0  # acceptance sigmoid steepness
    lambda_res: float = 0.85  # farmer reservation price as a fraction of spot (middleman bid)
    risk_budget_frac: float = 0.25  # B_risk as a fraction of spot price
    cvar_beta: float = 0.95
    mse_fixed_margin: float = 0.12  # MSE strategy: G = (1-c_spoil) * P_hat * (1 - margin) - c_ops
    naive_discount: float = 0.90

    # --- tau-DACI ---
    daci_gamma: float = 0.03
    daci_window: int = 60

    # --- walk-forward ---
    initial_train_days: int = 3 * 365
    refit_every_days: int = 182
    calibration_days: int = 180

    # --- models ---
    seed: int = 42
    lgbm_n_estimators: int = 300
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 15
    tcn_window: int = 56
    tcn_channels: int = 32
    tcn_epochs: int = 40
    tcn_patience: int = 6

    @property
    def raw_prices_path(self) -> Path:
        return self.data_dir / "raw" / "prices.csv"

    @property
    def weather_cache_path(self) -> Path:
        return self.data_dir / "cache" / "weather.parquet"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
