"""Evaluationslogik fuer Forecasting, Recommendation und Clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED


def _poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-9) -> float:
    """Berechnet eine numerisch robuste Poisson-Deviance."""

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.clip(y_pred, eps, None)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(y_true > 0, y_true / y_pred, 1.0)
        log_term = np.where(y_true > 0, y_true * np.log(ratio), 0.0)
    dev = 2.0 * np.mean(log_term - (y_true - y_pred))
    return float(dev)


def evaluate_forecasting(y_true: np.ndarray, predictions: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Berechnet MAE/RMSE/Poisson-Deviance sowie Daten fuer den Pred-vs-True-Plot."""

    rows = []
    binned_rows = []
    y_true_arr = np.asarray(y_true, dtype=float)

    for model_name, y_pred in predictions.items():
        y_pred_arr = np.asarray(y_pred, dtype=float)
        mae = mean_absolute_error(y_true_arr, y_pred_arr)
        rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))

        try:
            pdev = _poisson_deviance(y_true_arr, y_pred_arr)
        except Exception:
            pdev = np.nan

        rows.append(
            {
                "model": model_name,
                "MAE": float(mae),
                "RMSE": float(rmse),
                "PoissonDeviance": float(pdev) if np.isfinite(pdev) else np.nan,
            }
        )

        tmp = pd.DataFrame({"y_true": y_true_arr, "y_pred": y_pred_arr})
        tmp["bin"] = pd.qcut(tmp["y_pred"], q=20, duplicates="drop")
        agg = tmp.groupby("bin", observed=True).agg(mean_pred=("y_pred", "mean"), mean_true=("y_true", "mean"))
        for _, r in agg.reset_index().iterrows():
            binned_rows.append(
                {
                    "model": model_name,
                    "mean_pred": float(r["mean_pred"]),
                    "mean_true": float(r["mean_true"]),
                }
            )

    metrics_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    binned_df = pd.DataFrame(binned_rows)
    return metrics_df, binned_df


def evaluate_recommendation_topk(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    k: int = 10,
) -> pd.DataFrame:
    """Bewertet Top-K-Produktempfehlung je (location_id, date, timeslot).

    Ground Truth Ranking basiert auf dem uebergebenen `y_true`
    (z. B. `lambda_true` aus der Simulation).
    """

    if k <= 0:
        raise ValueError("k muss positiv sein.")

    eval_df = test_df[["location_id", "date", "timeslot", "product_id"]].copy()
    eval_df["orig_idx"] = np.arange(len(eval_df))
    eval_df["y_true"] = np.asarray(y_true, dtype=float)
    eval_df = eval_df.sort_values(["location_id", "date", "timeslot", "product_id"]).reset_index(drop=True)

    group_indices = list(eval_df.groupby(["location_id", "date", "timeslot"], sort=False).indices.values())

    discount = 1.0 / np.log2(np.arange(2, k + 2))
    results = []

    for model_name, y_pred in predictions.items():
        y_pred_arr = np.asarray(y_pred, dtype=float)
        y_pred_sorted = y_pred_arr[eval_df["orig_idx"].to_numpy(dtype=int)]
        y_true_sorted = eval_df["y_true"].to_numpy(dtype=float)

        precision_vals = []
        ndcg_vals = []

        for idx in group_indices:
            idx_arr = np.asarray(idx, dtype=int)
            true_vals = y_true_sorted[idx_arr]
            pred_vals = y_pred_sorted[idx_arr]

            pred_order = np.argsort(-pred_vals, kind="mergesort")
            true_order = np.argsort(-true_vals, kind="mergesort")

            pred_top = pred_order[:k]
            true_top = true_order[:k]

            precision = len(set(pred_top).intersection(set(true_top))) / float(k)
            precision_vals.append(precision)

            gains_pred = true_vals[pred_top]
            gains_ideal = true_vals[true_top]
            dcg = float(np.sum(gains_pred * discount))
            idcg = float(np.sum(gains_ideal * discount))
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcg_vals.append(ndcg)

        results.append(
            {
                "model": model_name,
                "precision_at_10": float(np.mean(precision_vals)) if precision_vals else np.nan,
                "ndcg_at_10": float(np.mean(ndcg_vals)) if ndcg_vals else np.nan,
                "num_contexts": len(group_indices),
            }
        )

    return pd.DataFrame(results).sort_values("ndcg_at_10", ascending=False).reset_index(drop=True)


def run_location_clustering(location_profile_df: pd.DataFrame) -> dict[str, Any]:
    """Fuehrt K-Means fuer k=4..8 aus und waehlt k per Silhouette."""

    feature_cols = [
        "slot_share_morning",
        "slot_share_midday",
        "slot_share_evening",
        "slot_share_night",
        "drink_share",
        "snack_share",
        "exotic_share",
        "avg_price_sold",
        "avg_healthy_sold",
    ]

    X = location_profile_df[feature_cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    best_k = None
    best_sil = -np.inf
    best_labels = None
    sil_rows = []

    for k in range(4, 9):
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=20)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        sil_rows.append({"k": k, "silhouette": float(sil)})
        if sil > best_sil:
            best_sil = float(sil)
            best_k = k
            best_labels = labels

    if best_labels is None or best_k is None:
        raise ValueError("Clustering konnte nicht ausgefuehrt werden.")

    result_df = location_profile_df.copy()
    result_df["cluster"] = best_labels.astype(int)
    result_df["best_k"] = int(best_k)
    result_df["best_silhouette"] = float(best_sil)

    cluster_profiles = (
        result_df.groupby("cluster", observed=True)[feature_cols]
        .mean()
        .reset_index()
        .sort_values("cluster")
    )
    silhouette_df = pd.DataFrame(sil_rows)

    return {
        "clustering_results": result_df,
        "cluster_profiles": cluster_profiles,
        "silhouette_table": silhouette_df,
        "best_k": int(best_k),
        "best_silhouette": float(best_sil),
    }
