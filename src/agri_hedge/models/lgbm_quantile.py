"""Multi-quantile LightGBM (one booster per quantile) and an MSE point-forecast baseline."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from agri_hedge.config import QUANTILES, get_settings

CATEGORICAL = ["commodity_code"]


def _base_params(seed: int) -> dict:
    s = get_settings()
    return dict(
        n_estimators=s.lgbm_n_estimators,
        learning_rate=s.lgbm_learning_rate,
        num_leaves=s.lgbm_num_leaves,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        n_jobs=4,
        verbose=-1,
    )


def _prep(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in CATEGORICAL:
        if c in X:
            X[c] = X[c].astype("int32").astype("category")
    return X


class LGBMQuantileModel:
    """Independent quantile boosters; crossing is repaired by sorting each row."""

    def __init__(self, quantiles: tuple[float, ...] = QUANTILES, seed: int | None = None, **overrides):
        self.quantiles = tuple(quantiles)
        self.seed = get_settings().seed if seed is None else seed
        self.params = {**_base_params(self.seed), **overrides}
        self.models: list[lgb.LGBMRegressor] = []
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> LGBMQuantileModel:
        Xp = _prep(X)
        self.feature_names = list(X.columns)
        y = np.asarray(y, dtype="float64")
        self.models = [
            lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params).fit(Xp, y)
            for q in self.quantiles
        ]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xp = _prep(X[self.feature_names])
        preds = np.column_stack([m.predict(Xp) for m in self.models])
        return np.sort(preds, axis=1)


class LGBMPointModel:
    """Standard squared-error LightGBM -- the 'MSE forecaster' baseline."""

    def __init__(self, seed: int | None = None, **overrides):
        self.seed = get_settings().seed if seed is None else seed
        self.params = {**_base_params(self.seed), **overrides}
        self.model: lgb.LGBMRegressor | None = None
        self.feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: np.ndarray | pd.Series) -> LGBMPointModel:
        self.feature_names = list(X.columns)
        self.model = lgb.LGBMRegressor(objective="regression", **self.params).fit(
            _prep(X), np.asarray(y, dtype="float64")
        )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit() first"
        return self.model.predict(_prep(X[self.feature_names]))
