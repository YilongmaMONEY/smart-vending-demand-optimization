"""Entry-Point fuer die Smart-Vending-Simulation und ML-Evaluation.

Start mit:
    python main.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.config import (
    END_DATE,
    LOCATION_COLUMNS,
    LOCATION_TYPES,
    N_PRODUCTS,
)
from src.config import (
    Paths,
    PRODUCT_COLUMNS,
    RANDOM_SEED,
    SALES_COLUMNS,
    SIM_PARAMS,
    START_DATE,
    WEATHER_COLUMNS,
)
from src.evaluate import evaluate_forecasting, evaluate_recommendation_topk, run_location_clustering
from src.features import prepare_ml_data
from src.generate_locations import generate_locations
from src.generate_products import generate_products
from src.generate_weather import generate_weather
from src.models import fit_models, predict_models
from src.plots import (
    build_additional_sales_plots_and_metrics,
    export_and_plot_top10_products_by_location_type,
    plot_category_mix,
    plot_cluster_profiles,
    plot_exotic_share,
    plot_pred_vs_true_binned,
    plot_reco_metrics,
    plot_sales_heatmap,
    plot_timeslot_profile,
    plot_weather_timeline,
    write_summary_tables,
)
from src.simulate_sales import simulate_sales


def ensure_directories(paths: Paths) -> None:
    Path(paths.data_dir).mkdir(parents=True, exist_ok=True)
    Path(paths.outputs_dir).mkdir(parents=True, exist_ok=True)


def write_sim_params(paths: Paths) -> None:
    params_out = dict(SIM_PARAMS)
    params_out["date_range"] = {"start": START_DATE, "end": END_DATE}
    params_out["python_target"] = "3.11"
    with open(paths.sim_params_json, "w", encoding="utf-8") as f:
        json.dump(params_out, f, indent=2)


def create_sales_sample_xlsx(
    sales_csv_path: str,
    output_xlsx_path: str,
    n_samples: int = 50_000,
    seed: int = RANDOM_SEED,
    chunksize: int = 250_000,
) -> int:
    """Erstellt eine reproduzierbare Stichprobe aus sales.csv als XLSX."""

    expected_total_rows = 8_176_000
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(expected_total_rows, size=n_samples, replace=False)
    sample_idx.sort()

    ptr = 0
    seen = 0
    sampled_parts = []

    for chunk in pd.read_csv(sales_csv_path, chunksize=chunksize):
        n = len(chunk)
        start = seen
        end = seen + n
        left = np.searchsorted(sample_idx, start, side="left")
        right = np.searchsorted(sample_idx, end, side="left")
        if right > left:
            local_positions = sample_idx[left:right] - start
            sampled_parts.append(chunk.iloc[local_positions].copy())
        ptr = right
        seen = end

    if seen != expected_total_rows:
        raise ValueError(f"sales.csv hat {seen} Zeilen statt {expected_total_rows}.")
    if ptr != len(sample_idx):
        raise ValueError("Nicht alle Stichprobenzeilen wurden gefunden.")

    sample_df = pd.concat(sampled_parts, ignore_index=True)
    if len(sample_df) != n_samples:
        raise ValueError("sales_sample.xlsx enthaelt nicht genau 50.000 Zeilen.")

    sample_df.to_excel(output_xlsx_path, index=False)
    return len(sample_df)


def validate_non_sales_tables(products: pd.DataFrame, locations: pd.DataFrame, weather: pd.DataFrame) -> None:
    if list(products.columns) != PRODUCT_COLUMNS:
        raise ValueError("products.csv-Spalten entsprechen nicht der Spezifikation.")
    if list(locations.columns) != LOCATION_COLUMNS:
        raise ValueError("locations.csv-Spalten entsprechen nicht der Spezifikation.")
    if list(weather.columns) != WEATHER_COLUMNS:
        raise ValueError("weather.csv-Spalten entsprechen nicht der Spezifikation.")

    if len(products) != N_PRODUCTS:
        raise ValueError("Produkteanzahl ist nicht 80.")
    if len(locations) != len(LOCATION_TYPES) * 10:
        raise ValueError("Standortanzahl ist nicht 70.")

    if (products["price_eur"] <= 0).any():
        raise ValueError("Mindestens ein Produktpreis ist <= 0.")

    for col in ["healthy_score", "sugar_level", "salt_level"]:
        if ((products[col] < 0) | (products[col] > 1)).any():
            raise ValueError(f"Produktspalte {col} liegt ausserhalb [0,1].")

    for col in ["price_sensitivity", "health_preference", "exotic_openness"]:
        if ((locations[col] < 0) | (locations[col] > 1)).any():
            raise ValueError(f"Standortspalte {col} liegt ausserhalb [0,1].")

    if ((weather["temp_c"] < -10) | (weather["temp_c"] > 35)).any():
        raise ValueError("Wettertemperaturen ausserhalb plausibler Grenzen.")
    if (weather["precipitation_mm"] < 0).any():
        raise ValueError("Negativer Niederschlag gefunden.")


def validate_sales_csv(sales_csv_path: str) -> dict:
    expected_rows = 365 * 4 * 70 * 80
    required_cols = SALES_COLUMNS

    row_count = 0
    zero_count = 0
    missing_key_rows = 0
    negative_count_rows = 0

    key_cols = ["date", "timeslot", "location_id", "product_id"]

    for chunk in pd.read_csv(sales_csv_path, chunksize=250_000):
        if list(chunk.columns) != required_cols:
            raise ValueError("sales.csv-Spalten entsprechen nicht der Spezifikation.")

        row_count += len(chunk)
        zero_count += int((chunk["sales_count"] == 0).sum())
        negative_count_rows += int((chunk["sales_count"] < 0).sum())
        missing_key_rows += int(chunk[key_cols].isna().any(axis=1).sum())

        if ((chunk["price_eur"] <= 0).any()):
            raise ValueError("sales.csv enthaelt price_eur <= 0.")
        if ((chunk["healthy_score"] < 0) | (chunk["healthy_score"] > 1)).any():
            raise ValueError("sales.csv enthaelt healthy_score ausserhalb [0,1].")
        for col in ["is_rainy", "is_hot_day", "is_cold_day"]:
            if (~chunk[col].isin([0, 1])).any():
                raise ValueError(f"sales.csv enthaelt ungueltige Werte in {col}.")
        if (chunk["lambda_true"] <= 0).any():
            raise ValueError("sales.csv enthaelt lambda_true <= 0.")
        if ((chunk["p_nonzero_true"] < 0) | (chunk["p_nonzero_true"] > 1)).any():
            raise ValueError("sales.csv enthaelt p_nonzero_true ausserhalb [0,1].")

    if row_count != expected_rows:
        raise ValueError(f"sales.csv Zeilenzahl {row_count} statt {expected_rows}.")
    if negative_count_rows > 0:
        raise ValueError("sales.csv enthaelt negative sales_count-Werte.")
    if missing_key_rows > 0:
        raise ValueError("sales.csv enthaelt fehlende Schluesselwerte.")

    return {
        "row_count": row_count,
        "zero_count": zero_count,
        "zero_share": zero_count / row_count if row_count else 0.0,
    }


def reproducibility_check(paths: Paths, summary_stats: dict) -> dict:
    """Vergleicht Kernstatistiken mit vorherigem Lauf (falls vorhanden)."""

    fingerprint_path = Path(paths.outputs_dir) / "run_fingerprint.json"

    current = {
        "seed": RANDOM_SEED,
        "total_rows": int(summary_stats["total_rows"]),
        "zero_share": round(float(summary_stats["zero_share"]), 6),
        "total_units": round(float(summary_stats["total_units"]), 2),
        "weather_temp_mean": round(float(summary_stats["weather_temp_mean"]), 3),
        "weather_precip_mean": round(float(summary_stats["weather_precip_mean"]), 3),
    }

    status = "baseline_gespeichert"
    previous_total_units = None
    if fingerprint_path.exists():
        previous = json.loads(fingerprint_path.read_text(encoding="utf-8"))
        previous_total_units = float(previous.get("total_units", np.nan))
        status = "identisch" if previous == current else "abweichend"

    fingerprint_path.write_text(json.dumps(current, indent=2), encoding="utf-8")
    return {
        "status": status,
        "previous_total_units": previous_total_units,
    }


def main() -> None:
    start_ts = perf_counter()
    paths = Paths()
    ensure_directories(paths)

    rng = np.random.default_rng(RANDOM_SEED)

    print("[1/8] Erzeuge Produkte, Standorte und Wetter...")
    products = generate_products(rng)
    locations = generate_locations(rng)
    weather = generate_weather(rng)

    validate_non_sales_tables(products, locations, weather)

    products.to_csv(paths.products_csv, index=False)
    locations.to_csv(paths.locations_csv, index=False)
    weather.to_csv(paths.weather_csv, index=False)
    write_sim_params(paths)

    print("[2/8] Simuliere Verkaeufe (sales.csv)...")
    sales_artifacts = simulate_sales(
        products=products,
        locations=locations,
        weather=weather,
        sim_params=SIM_PARAMS,
        output_csv_path=paths.sales_csv,
        rng=rng,
    )

    print("[3/8] Erzeuge sales_sample.xlsx (50.000 Zeilen)...")
    sample_n = create_sales_sample_xlsx(paths.sales_csv, paths.sales_sample_xlsx, n_samples=50_000, seed=RANDOM_SEED)

    print("[4/8] Erzeuge deskriptive Plots/Tabellen...")
    plot_sales_heatmap(sales_artifacts["heatmap"], os.path.join(paths.outputs_dir, "sales_heatmap_locationtype_timeslot.png"))
    plot_category_mix(sales_artifacts["category_mix"], os.path.join(paths.outputs_dir, "category_mix_by_location_type.png"))
    plot_exotic_share(sales_artifacts["exotic_share"], os.path.join(paths.outputs_dir, "exotic_share_by_location_type.png"))
    plot_weather_timeline(weather, os.path.join(paths.outputs_dir, "weather_timeline.png"))
    top10_df = export_and_plot_top10_products_by_location_type(
        sales_artifacts["top_products"],
        os.path.join(paths.outputs_dir, "top10_products_by_location_type.csv"),
        os.path.join(paths.outputs_dir, "top10_products_by_location_type.png"),
    )
    plot_timeslot_profile(
        sales_artifacts["heatmap"],
        os.path.join(paths.outputs_dir, "timeslot_profile_by_location_type.png"),
    )
    additional_plot_metrics = build_additional_sales_plots_and_metrics(
        sales_csv_path=paths.sales_csv,
        output_dir=paths.outputs_dir,
    )

    print("[5/8] Feature Engineering und Model Training...")
    ml_rng = np.random.default_rng(RANDOM_SEED)
    ml_data = prepare_ml_data(
        sales_csv_path=paths.sales_csv,
        locations=locations,
        products=products,
        rng=ml_rng,
    )

    train_sample = ml_data["train_sample"]
    test_full = ml_data["test_full"]
    target_col = ml_data["target_column"]

    models = fit_models(
        train_df=train_sample,
        categorical_features=ml_data["categorical_features"],
        numeric_features=ml_data["numeric_features"],
        target_column=target_col,
        baseline_table=ml_data["baseline_table"],
        global_train_mean=ml_data["global_train_mean"],
    )

    print("[6/8] Forecast-Evaluation...")
    y_test = test_full[target_col].to_numpy(dtype=float)
    predictions = predict_models(
        models=models,
        df=test_full,
        categorical_features=ml_data["categorical_features"],
        numeric_features=ml_data["numeric_features"],
    )

    forecast_metrics_df, binned_df = evaluate_forecasting(y_true=y_test, predictions=predictions)
    forecast_metrics_df.to_csv(os.path.join(paths.outputs_dir, "forecast_metrics.csv"), index=False)
    plot_pred_vs_true_binned(binned_df, os.path.join(paths.outputs_dir, "pred_vs_true.png"))

    print("[7/8] Recommendation + Clustering...")
    reco_y_true = test_full["lambda_true"].to_numpy(dtype=float)
    reco_metrics_df = evaluate_recommendation_topk(
        test_df=test_full,
        y_true=reco_y_true,
        predictions=predictions,
        k=10,
    )
    reco_metrics_df.to_csv(os.path.join(paths.outputs_dir, "reco_metrics.csv"), index=False)
    plot_reco_metrics(reco_metrics_df, os.path.join(paths.outputs_dir, "reco_metrics.png"))

    clustering = run_location_clustering(sales_artifacts["location_profile"])
    clustering_results_df = clustering["clustering_results"]
    clustering_results_df.to_csv(os.path.join(paths.outputs_dir, "clustering_results.csv"), index=False)
    clustering["silhouette_table"].to_csv(os.path.join(paths.outputs_dir, "clustering_silhouette.csv"), index=False)
    plot_cluster_profiles(clustering["cluster_profiles"], os.path.join(paths.outputs_dir, "cluster_profiles.png"))

    print("[8/8] Validierung und Summary...")
    sales_validation = validate_sales_csv(paths.sales_csv)
    sample_df = pd.read_excel(paths.sales_sample_xlsx)
    if len(sample_df) != 50_000:
        raise ValueError("sales_sample.xlsx enthaelt nicht exakt 50.000 Zeilen.")

    summary_stats = {
        "total_rows": sales_validation["row_count"],
        "zero_share": sales_validation["zero_share"],
        "total_units": float(sales_artifacts["total_units"]),
        "weather_temp_mean": float(weather["temp_c"].mean()),
        "weather_precip_mean": float(weather["precipitation_mm"].mean()),
    }
    repro_info = reproducibility_check(paths, summary_stats)
    repro_status = repro_info["status"]
    previous_total_units = repro_info["previous_total_units"]

    hot_day_count = int(weather["is_hot_day"].sum())
    cold_day_count = int(weather["is_cold_day"].sum())
    rainy_day_count = int(weather["is_rainy"].sum())

    zero_share_by_type_df = additional_plot_metrics["zero_share_by_location_type"].copy()

    summary_rows = [
        {"metric": "total_rows_sales", "segment": "global", "value": sales_validation["row_count"]},
        {"metric": "zero_share", "segment": "global", "value": round(sales_validation["zero_share"], 4)},
        {"metric": "total_units_sold", "segment": "global", "value": round(float(sales_artifacts["total_units"]), 2)},
        {"metric": "hot_day_count", "segment": "global", "value": hot_day_count},
        {"metric": "cold_day_count", "segment": "global", "value": cold_day_count},
        {"metric": "rainy_day_count", "segment": "global", "value": rainy_day_count},
        {"metric": "zero_share_overall", "segment": "global", "value": round(sales_validation["zero_share"], 4)},
        {"metric": "total_units_sold_overall", "segment": "global", "value": round(float(sales_artifacts["total_units"]), 2)},
        {"metric": "n_products", "segment": "global", "value": len(products)},
        {"metric": "n_locations", "segment": "global", "value": len(locations)},
        {"metric": "sales_sample_rows", "segment": "global", "value": sample_n},
        {"metric": "best_k_cluster", "segment": "global", "value": clustering["best_k"]},
        {"metric": "best_silhouette", "segment": "global", "value": round(clustering["best_silhouette"], 4)},
        {"metric": "reproducibility_status", "segment": "global", "value": repro_status},
    ]

    for _, row in zero_share_by_type_df.iterrows():
        summary_rows.append(
            {
                "metric": "zero_share_by_location_type",
                "segment": row["location_type"],
                "value": round(float(row["zero_share"]), 4),
            }
        )
        summary_rows.append(
            {
                "metric": "total_units_sold_by_location_type",
                "segment": row["location_type"],
                "value": round(float(row["total_units_sold"]), 2),
            }
        )

    for _, r in forecast_metrics_df.iterrows():
        summary_rows.append({"metric": "forecast_mae", "segment": r["model"], "value": round(float(r["MAE"]), 4)})
        summary_rows.append({"metric": "forecast_rmse", "segment": r["model"], "value": round(float(r["RMSE"]), 4)})

    for _, r in reco_metrics_df.iterrows():
        summary_rows.append(
            {
                "metric": "precision_at_10",
                "segment": r["model"],
                "value": round(float(r["precision_at_10"]), 4),
            }
        )
        summary_rows.append(
            {
                "metric": "ndcg_at_10",
                "segment": r["model"],
                "value": round(float(r["ndcg_at_10"]), 4),
            }
        )

    write_summary_tables(summary_rows, os.path.join(paths.outputs_dir, "summary_tables.csv"))

    top_locations = (
        sales_artifacts["location_totals"]
        .sort_values("sales_sum", ascending=False)
        .head(5)[["location_id", "location_type", "sales_sum"]]
    )
    top_products = (
        sales_artifacts["product_totals"]
        .sort_values("sales_sum", ascending=False)
        .head(5)[["product_id", "name", "sales_sum"]]
    )

    elapsed = perf_counter() - start_ts

    print("\n--- Kurz-Zusammenfassung ---")
    print(f"Zeilen in sales.csv: {sales_validation['row_count']:,}")
    print(f"Nullanteil sales_count: {sales_validation['zero_share']:.2%}")
    print(f"Hot Days (temp >= 25C): {hot_day_count}")
    print(f"Cold Days (temp <= 2C): {cold_day_count}")
    print(f"Rainy Days: {rainy_day_count}")

    hot_day_ok = hot_day_count >= 5
    zero_share_ok = 0.95 <= sales_validation["zero_share"] <= 0.98
    print(f"QA Hot-Day-Kriterium (>=5): {'OK' if hot_day_ok else 'WARN'}")
    print(f"QA Zero-Share-Kriterium (0.95-0.98): {'OK' if zero_share_ok else 'WARN'}")
    if previous_total_units is not None and np.isfinite(previous_total_units):
        delta_units = float(sales_artifacts["total_units"]) - float(previous_total_units)
        delta_pct = (delta_units / previous_total_units * 100.0) if previous_total_units != 0 else np.nan
        print(
            "QA Total Units Delta vs vorheriger Lauf: "
            f"{delta_units:+.0f} ({delta_pct:+.2f}%)"
        )
    else:
        print("QA Total Units Delta vs vorheriger Lauf: keine Vergleichsbasis")

    print("Top-5 Standorte (Absatz):")
    print(top_locations.to_string(index=False))
    print("Top-5 Produkte (Absatz):")
    print(top_products.to_string(index=False))
    print(f"Laufzeit gesamt: {elapsed/60:.2f} Minuten")


if __name__ == "__main__":
    main()
