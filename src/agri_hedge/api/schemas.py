"""Pydantic v2 request/response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Commodity = Literal["Tomato", "Onion", "Potato"]
Horizon = Literal[3, 7, 14]


class QuoteRequest(BaseModel):
    commodity: Commodity
    tau: Horizon = Field(7, description="Contract horizon in days")
    spot_price: float | None = Field(None, gt=0, description="Today's modal price (Rs/quintal); defaults to last print")
    spoilage_rate: float | None = Field(None, ge=0, lt=0.9)
    ops_cost: float | None = Field(None, ge=0, description="Absolute per-unit ops cost (Rs/quintal)")
    risk_budget: float | None = Field(None, ge=0, description="B_risk: max CVaR_95 of per-unit loss (Rs/quintal)")
    calibration: Literal["daci", "static"] = "daci"
    persist: bool = True

    model_config = ConfigDict(json_schema_extra={"example": {
        "commodity": "Tomato", "tau": 7, "spot_price": 1800, "spoilage_rate": 0.08, "risk_budget": 450}})


class Interval(BaseModel):
    lower: float
    upper: float
    coverage_target: float
    alpha_t: float
    calibration: str


class Distribution(BaseModel):
    u: list[float]
    price: list[float]


class QuoteResponse(BaseModel):
    commodity: str
    tau: int
    as_of: str
    spot_price: float
    spoilage_rate: float
    ops_cost: float
    risk_budget: float
    guaranteed_price: float
    decision: Literal["quote", "decline"]
    feasible: bool
    acceptance_prob: float
    expected_profit: float
    expected_value: float
    var_95: float
    cvar_95: float
    expected_settlement_price: float
    safety_buffer: float
    interval: Interval
    quantiles: dict[str, float]
    raw_quantiles: dict[str, float]
    distribution: Distribution
    latency_ms: dict[str, float]
    audit_id: int | None = None


class WeatherShockIn(BaseModel):
    rain_pct: float = Field(0.0, ge=-100, le=1000, description="% change in trailing rainfall (+150 = x2.5)")
    rain_days: int = Field(14, ge=1, le=60)
    heat_c: float = Field(0.0, ge=-10, le=10, description="Additive temperature anomaly (deg C)")
    heat_days: int = Field(7, ge=1, le=60)


class StressRequest(QuoteRequest):
    shock: WeatherShockIn = WeatherShockIn(rain_pct=150.0, heat_c=4.0)
    persist: bool = False


class StressDelta(BaseModel):
    guaranteed_price: float
    acceptance_prob: float
    expected_settlement_price: float
    cvar_95: float
    interval_width: float
    interval_width_pct: float
    safety_buffer: float


class StressResponse(BaseModel):
    baseline: QuoteResponse
    shocked: QuoteResponse
    shock: WeatherShockIn
    delta: StressDelta


class AuditQuote(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    kind: str
    commodity: str
    tau: int
    as_of: str
    spot_price: float
    risk_budget: float
    guaranteed_price: float
    decision: str
    acceptance_prob: float
    expected_profit: float
    cvar_95: float
    interval_lower: float
    interval_upper: float
    alpha_t: float


class Health(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    database: bool
    data_source: str | None = None
    as_of: str | None = None
    horizons: list[int] = []
    detail: str | None = None
