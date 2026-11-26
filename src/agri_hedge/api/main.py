"""FastAPI service: /health, /quote, /stress-test, /backtest, /quotes.

No `from __future__ import annotations` here: FastAPI must resolve the locally-defined
`EngineDep` dependency annotation at runtime.
"""


import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, Request

from agri_hedge.api.db import Database
from agri_hedge.api.schemas import (
    AuditQuote,
    Health,
    QuoteRequest,
    QuoteResponse,
    StressRequest,
    StressResponse,
)
from agri_hedge.config import Settings, get_settings
from agri_hedge.pricing.engine import ModelNotReady, QuoteEngine, WeatherShock

logger = logging.getLogger(__name__)
STRATEGIES = ("naive_spot_discount", "mse_fixed_margin", "static_quantile_cvar", "daci_cvar")


class BacktestStore:
    def __init__(self, artifacts_dir: Path):
        self.dir = artifacts_dir

    @lru_cache(maxsize=1)  # noqa: B019 -- one store per app
    def summary(self) -> dict:
        path = self.dir / "backtest_summary.json"
        if not path.exists():
            raise FileNotFoundError(path)
        return json.loads(path.read_text())

    @lru_cache(maxsize=1)  # noqa: B019
    def timeseries(self) -> pd.DataFrame:
        return pd.read_parquet(self.dir / "backtest_timeseries.parquet")


def _series_payload(ts: pd.DataFrame, commodity: str, tau: int, alpha: float) -> dict[str, Any]:
    settle = pd.to_datetime(ts["date"]) + pd.to_timedelta(ts["tau"], unit="D")
    pnl = {}
    for s in STRATEGIES:
        d = ts[f"{s}__pnl"].groupby(settle).sum().sort_index()
        d = d.reindex(pd.date_range(d.index.min(), d.index.max()), fill_value=0.0)
        weekly = d.cumsum().resample("W").last()
        dd = weekly - weekly.cummax()
        pnl[s] = {"cum_pnl": weekly.round(2).tolist(), "drawdown": dd.round(2).tolist()}
    pnl_dates = [str(x.date()) for x in weekly.index]
    sub = ts[(ts["commodity"] == commodity) & (ts["tau"] == tau)].sort_values("date")
    y = sub["y"]
    cov = {}
    for name in ("static", "daci"):
        hit = ((y >= sub[f"L_{name}"]) & (y <= sub[f"U_{name}"])).astype(float)
        cov[name] = hit.rolling(60, min_periods=20).mean().round(4).fillna(-1).tolist()
    return {
        "pnl": {"dates": pnl_dates, **pnl},
        "calibration": {
            "commodity": commodity, "tau": tau, "target": 1 - alpha,
            "dates": [str(d.date()) for d in pd.to_datetime(sub["date"])],
            "spot": sub["spot"].round(2).tolist(),
            "settle": sub["settle"].round(2).tolist(),
            "lower_daci": (sub["spot"] * np.exp(sub["L_daci"])).round(2).tolist(),
            "upper_daci": (sub["spot"] * np.exp(sub["U_daci"])).round(2).tolist(),
            "lower_static": (sub["spot"] * np.exp(sub["L_static"])).round(2).tolist(),
            "upper_static": (sub["spot"] * np.exp(sub["U_static"])).round(2).tolist(),
            "alpha_daci": sub["alpha_daci"].round(4).tolist(),
            "rolling_coverage_60": cov,
        },
    }


def create_app(settings: Settings | None = None, engine: QuoteEngine | None = None,
               database_url: str | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(title="agri-hedge risk engine", version="0.1.0",
                  description="Perishable-commodity price guarantees: quantile forecasts, tau-DACI, CVaR quoting.")
    db = Database(database_url or settings.database_url)
    db.create_all()
    app.state.db = db
    app.state.settings = settings
    app.state.engine = engine
    app.state.engine_error = None
    app.state.backtest = BacktestStore(settings.artifacts_dir)

    def get_engine(request: Request) -> QuoteEngine:
        st = request.app.state
        if st.engine is None:
            try:
                st.engine = QuoteEngine.load(settings=settings)
            except ModelNotReady as err:
                st.engine_error = str(err)
                raise HTTPException(status_code=503, detail=str(err)) from err
        return st.engine

    EngineDep = Annotated[QuoteEngine, Depends(get_engine)]

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        db_ok = request.app.state.db.ping()
        try:
            eng = get_engine(request)
        except HTTPException as err:
            return Health(status="degraded", model_loaded=False, database=db_ok, detail=str(err.detail))
        return Health(status="ok" if db_ok else "degraded", model_loaded=True, database=db_ok,
                      data_source=eng.meta.get("data_source"), as_of=str(eng.as_of.date()),
                      horizons=sorted(eng.horizons))

    def _quote(eng: QuoteEngine, req: QuoteRequest) -> dict:
        try:
            return eng.quote(req.commodity, req.tau, spot=req.spot_price, spoilage=req.spoilage_rate,
                             ops_cost=req.ops_cost, risk_budget=req.risk_budget,
                             calibration=req.calibration)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err

    @app.post("/quote", response_model=QuoteResponse)
    def quote(req: QuoteRequest, eng: EngineDep, request: Request) -> QuoteResponse:
        res = _quote(eng, req)
        if req.persist:
            res["audit_id"] = request.app.state.db.log_quote(res, req.model_dump(), kind="quote").id
        return QuoteResponse(**res)

    @app.post("/stress-test", response_model=StressResponse)
    def stress_test(req: StressRequest, eng: EngineDep, request: Request) -> StressResponse:
        shock = WeatherShock(**req.shock.model_dump())
        try:
            res = eng.stress_test(req.commodity, req.tau, shock, spot=req.spot_price,
                                  spoilage=req.spoilage_rate, ops_cost=req.ops_cost,
                                  risk_budget=req.risk_budget, calibration=req.calibration)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        base, shocked, delta = res["baseline"], res["shocked"], res["delta"]
        if req.persist:
            shocked["audit_id"] = request.app.state.db.log_quote(shocked, req.model_dump(), kind="stress").id
        return StressResponse(baseline=QuoteResponse(**base), shocked=QuoteResponse(**shocked),
                              shock=req.shock, delta=delta)

    @app.get("/backtest")
    def backtest(request: Request, commodity: str = "Tomato", tau: int = 7,
                 include_timeseries: bool = True) -> dict:
        store: BacktestStore = request.app.state.backtest
        try:
            summary = store.summary()
        except FileNotFoundError as err:
            raise HTTPException(status_code=404, detail="no backtest artifacts; run scripts/run_pipeline.py") from err
        out = {k: summary[k] for k in ("meta", "scorecard", "scorecard_by_tau", "scorecard_by_commodity",
                                       "forecast_metrics", "pareto", "shock_case_study", "quote_latency")
               if k in summary}
        out["daci_gamma_sensitivity"] = summary.get("daci_gamma_sensitivity", [])
        if include_timeseries:
            ts = store.timeseries()
            if not ((ts["commodity"] == commodity) & (ts["tau"] == tau)).any():
                raise HTTPException(status_code=422, detail=f"no series for {commodity}/tau={tau}")
            out["timeseries"] = _series_payload(ts, commodity, tau, summary["meta"]["settings"]["alpha"])
        return out

    @app.get("/quotes", response_model=list[AuditQuote])
    def quotes(request: Request, limit: Annotated[int, Query(ge=1, le=1000)] = 50,
               commodity: str | None = None) -> list[AuditQuote]:
        rows = request.app.state.db.list_quotes(limit=limit, commodity=commodity)
        return [AuditQuote.model_validate(r) for r in rows]

    return app


app = create_app()
