"""Modelldefinitionen fuer Nachfrageprognose.

Enthaelt:
- Baseline-Mittelwertmodell pro (location_type, timeslot, product_id)
- PoissonRegressor mit One-Hot + Skalierung
- HistGradientBoostingRegressor mit ordinal kodierten Kategorien
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import RANDOM_SEED


@dataclass
class BaselineMeanModel:
    """Gruppenbasierte Baseline mit globalem Fallback."""

    baseline_table: pd.DataFrame
    global_mean: float

    def __post_init__(self) -> None:
        keyed = self.baseline_table.set_index(["location_type", "timeslot", "product_id"]) [
            "baseline_mean"
        ]
        self._map = keyed.to_dict()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        keys = list(zip(df["location_type"], df["timeslot"], df["product_id"]))
        preds = np.array([self._map.get(k, self.global_mean) for k in keys], dtype=float)
        return np.clip(preds, 0.0, None)


def fit_models(
    train_df: pd.DataFrame,
    categorical_features: list[str],
    numeric_features: list[str],
    target_column: str,
    baseline_table: pd.DataFrame,
    global_train_mean: float,
) -> dict[str, Any]:
    """Trainiert Baseline-, Poisson- und HGBR-Modell."""

    X_train = train_df[categorical_features + numeric_features]
    y_train = train_df[target_column].astype(float).to_numpy()

    baseline_model = BaselineMeanModel(
        baseline_table=baseline_table,
        global_mean=float(global_train_mean),
    )

    poisson_preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
            ("num", StandardScaler(), numeric_features),
        ],
        remainder="drop",
    )
    poisson_model = Pipeline(
        steps=[
            ("preprocess", poisson_preprocessor),
            (
                "model",
                PoissonRegressor(alpha=1e-6, max_iter=400),
            ),
        ]
    )
    poisson_model.fit(X_train, y_train)

    hgbr_preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_features,
            ),
            ("num", "passthrough", numeric_features),
        ],
        remainder="drop",
    )
    hgbr_model = Pipeline(
        steps=[
            ("preprocess", hgbr_preprocessor),
            (
                "model",
                HistGradientBoostingRegressor(
                    loss="poisson",
                    learning_rate=0.06,
                    max_iter=220,
                    max_depth=6,
                    min_samples_leaf=40,
                    l2_regularization=0.08,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    hgbr_model.fit(X_train, y_train)

    return {
        "Baseline": baseline_model,
        "PoissonRegressor": poisson_model,
        "HistGradientBoostingRegressor": hgbr_model,
    }


def predict_models(
    models: dict[str, Any],
    df: pd.DataFrame,
    categorical_features: list[str],
    numeric_features: list[str],
) -> dict[str, np.ndarray]:
    """Erzeugt nicht-negative Vorhersagen fuer alle Modelle."""

    X = df[categorical_features + numeric_features]
    preds = {}

    for model_name, model in models.items():
        if isinstance(model, BaselineMeanModel):
            yhat = model.predict(df)
        else:
            yhat = model.predict(X)
        preds[model_name] = np.clip(np.asarray(yhat, dtype=float), 0.0, None)

    return preds
