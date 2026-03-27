"""Feature Engineering und zeitbasierter Train/Test-Split.

Annahmen:
- Train: 01.04.2025 bis 31.01.2026.
- Test: 01.02.2026 bis 31.03.2026.
- Modelltraining nutzt standardmaessig eine reproduzierbare,
  strata-bewusste Train-Stichprobe (Monat x Timeslot x LocationType).
- Das Testset bleibt vollstaendig.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    FOOTFALL_MAP,
    ML_TRAIN_SAMPLE_SIZE,
    TEST_START_DATE,
    TRAIN_END_DATE,
)


CATEGORICAL_FEATURES = [
    "location_type",
    "timeslot",
    "category",
    "subcategory",
    "brand_type",
]

NUMERIC_FEATURES = [
    "weekday_flag",
    "month",
    "temp_c",
    "precipitation_mm",
    "is_rainy",
    "is_hot_day",
    "is_cold_day",
    "price_eur",
    "healthy_score",
    "exotic_flag",
    "caffeine_flag",
    "warm_food_flag",
    "sugar_level",
    "salt_level",
    "footfall_encoded",
    "price_sensitivity",
    "health_preference",
    "exotic_openness",
]

TARGET_COLUMN = "sales_count"
META_COLUMNS = ["date", "location_id", "product_id"]
AUX_COLUMNS = ["lambda_true", "p_nonzero_true"]
STRATA_COLUMNS = ["month", "timeslot", "location_type"]


def _compute_train_stratum_counts(
    sales_csv_path: str,
    train_end: pd.Timestamp,
    chunksize: int,
) -> tuple[dict[tuple[int, str, str], int], int]:
    counts: dict[tuple[int, str, str], int] = defaultdict(int)
    total_train_rows = 0

    usecols = ["date", "month", "timeslot", "location_type"]
    for chunk in pd.read_csv(sales_csv_path, usecols=usecols, parse_dates=["date"], chunksize=chunksize):
        train_chunk = chunk.loc[chunk["date"] <= train_end]
        if train_chunk.empty:
            continue

        grp = train_chunk.groupby(STRATA_COLUMNS, observed=True).size()
        for key, value in grp.items():
            counts[(int(key[0]), str(key[1]), str(key[2]))] += int(value)

        total_train_rows += int(train_chunk.shape[0])

    return dict(counts), total_train_rows


def _allocate_stratified_quotas(
    stratum_counts: dict[tuple[int, str, str], int],
    sample_size: int,
) -> tuple[dict[tuple[int, str, str], int], int]:
    total_rows = int(sum(stratum_counts.values()))
    if total_rows <= 0:
        raise ValueError("Keine Train-Zeilen fuer strata-bewusstes Sampling gefunden.")

    target = min(int(sample_size), total_rows)

    raw_quota = {}
    quotas = {}
    base_sum = 0

    for key, cnt in stratum_counts.items():
        q = target * (cnt / total_rows)
        raw_quota[key] = q
        q_floor = min(cnt, int(np.floor(q)))
        quotas[key] = q_floor
        base_sum += q_floor

    remaining = target - base_sum
    ordered_keys = sorted(
        stratum_counts.keys(),
        key=lambda k: (raw_quota[k] - quotas[k], stratum_counts[k]),
        reverse=True,
    )

    for key in ordered_keys:
        if remaining <= 0:
            break
        if quotas[key] < stratum_counts[key]:
            quotas[key] += 1
            remaining -= 1

    if remaining > 0:
        for key in sorted(stratum_counts.keys(), key=lambda k: stratum_counts[k], reverse=True):
            if remaining <= 0:
                break
            capacity = stratum_counts[key] - quotas[key]
            if capacity <= 0:
                continue
            add = min(capacity, remaining)
            quotas[key] += add
            remaining -= add

    if remaining != 0:
        raise ValueError("Strata-Quota-Allokation konnte Zielgroesse nicht erreichen.")

    return quotas, target


def _draw_stratum_positions(
    stratum_counts: dict[tuple[int, str, str], int],
    quotas: dict[tuple[int, str, str], int],
    rng: np.random.Generator,
) -> dict[tuple[int, str, str], np.ndarray]:
    positions: dict[tuple[int, str, str], np.ndarray] = {}

    for key, cnt in stratum_counts.items():
        q = int(quotas.get(key, 0))
        if q <= 0:
            positions[key] = np.array([], dtype=np.int64)
            continue
        sampled = np.sort(rng.choice(cnt, size=q, replace=False).astype(np.int64))
        positions[key] = sampled

    return positions


def prepare_ml_data(
    sales_csv_path: str,
    locations: pd.DataFrame,
    products: pd.DataFrame,
    rng: np.random.Generator,
    chunksize: int = 250_000,
) -> dict[str, Any]:
    """Erstellt Modellfeatures, Train-Stichprobe, Testset und Baseline-Referenz.

    Returns
    -------
    dict
        Enthalten sind `train_sample`, `test_full`, `baseline_table`,
        `global_train_mean`, `categorical_features`, `numeric_features`.
    """

    train_end = pd.to_datetime(TRAIN_END_DATE)
    test_start = pd.to_datetime(TEST_START_DATE)

    loc_lookup = locations[
        ["location_id", "footfall_level", "price_sensitivity", "health_preference", "exotic_openness"]
    ].copy()
    prod_lookup = products[["product_id", "sugar_level", "salt_level", "brand_type"]].copy()

    # Pass 1: Strata-Groessen fuer Train bestimmen.
    stratum_counts, total_train_rows = _compute_train_stratum_counts(
        sales_csv_path=sales_csv_path,
        train_end=train_end,
        chunksize=chunksize,
    )
    quotas, target_sample_size = _allocate_stratified_quotas(
        stratum_counts=stratum_counts,
        sample_size=ML_TRAIN_SAMPLE_SIZE,
    )
    sampled_positions = _draw_stratum_positions(stratum_counts, quotas, rng)

    sampled_train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    baseline_sum = defaultdict(float)
    baseline_count = defaultdict(int)
    global_sum = 0.0
    global_count = 0

    train_seen_per_stratum: dict[tuple[int, str, str], int] = defaultdict(int)

    usecols = [
        "date",
        "timeslot",
        "location_id",
        "product_id",
        "sales_count",
        "location_type",
        "category",
        "subcategory",
        "price_eur",
        "healthy_score",
        "exotic_flag",
        "caffeine_flag",
        "warm_food_flag",
        "weekday_flag",
        "month",
        "temp_c",
        "precipitation_mm",
        "is_rainy",
        "is_hot_day",
        "is_cold_day",
        "lambda_true",
        "p_nonzero_true",
    ]

    # Pass 2: Features aufbauen + strata-bewusste Stichprobe ziehen.
    for chunk in pd.read_csv(sales_csv_path, usecols=usecols, parse_dates=["date"], chunksize=chunksize):
        chunk = chunk.merge(loc_lookup, on="location_id", how="left")
        chunk = chunk.merge(prod_lookup, on="product_id", how="left")

        chunk["footfall_encoded"] = chunk["footfall_level"].map(FOOTFALL_MAP).astype(float)

        for col in ["is_rainy", "is_hot_day", "is_cold_day", "weekday_flag"]:
            chunk[col] = chunk[col].astype(int)

        # Konsistente Datentypen fuer Features
        for col in CATEGORICAL_FEATURES:
            chunk[col] = chunk[col].astype(str)

        train_mask = chunk["date"] <= train_end
        test_mask = chunk["date"] >= test_start

        train_chunk = chunk.loc[train_mask].reset_index(drop=True)
        test_chunk = chunk.loc[test_mask].reset_index(drop=True)

        if not train_chunk.empty:
            grp = train_chunk.groupby(["location_type", "timeslot", "product_id"], observed=True)[
                "sales_count"
            ].agg(["sum", "count"])
            for idx, row in grp.iterrows():
                baseline_sum[idx] += float(row["sum"])
                baseline_count[idx] += int(row["count"])

            global_sum += float(train_chunk["sales_count"].sum())
            global_count += int(train_chunk.shape[0])

            sampled_local_indices: list[np.ndarray] = []
            groups = train_chunk.groupby(STRATA_COLUMNS, sort=False, observed=True).indices
            for raw_key, idx_arr in groups.items():
                key = (int(raw_key[0]), str(raw_key[1]), str(raw_key[2]))
                idx_np = np.asarray(idx_arr, dtype=np.int64)

                start = train_seen_per_stratum[key]
                end = start + idx_np.size

                draw_positions = sampled_positions.get(key)
                if draw_positions is not None and draw_positions.size > 0:
                    left = np.searchsorted(draw_positions, start, side="left")
                    right = np.searchsorted(draw_positions, end, side="left")
                    if right > left:
                        rel_pos = draw_positions[left:right] - start
                        sampled_local_indices.append(idx_np[rel_pos])

                train_seen_per_stratum[key] = end

            if sampled_local_indices:
                picked = np.concatenate(sampled_local_indices)
                picked.sort()
                sampled_train_parts.append(train_chunk.iloc[picked].copy())

        if not test_chunk.empty:
            test_parts.append(test_chunk)

    for key, cnt in stratum_counts.items():
        if train_seen_per_stratum.get(key, 0) != cnt:
            raise ValueError(f"Stratum-Count inkonsistent fuer {key}: {train_seen_per_stratum.get(key, 0)} vs {cnt}")

    if global_count != total_train_rows:
        raise ValueError(f"Train-Gesamtzeilen inkonsistent: {global_count} vs {total_train_rows}")

    train_sample = pd.concat(sampled_train_parts, ignore_index=True)
    test_full = pd.concat(test_parts, ignore_index=True)

    if len(train_sample) != target_sample_size:
        raise ValueError(
            f"Train-Stichprobe hat {len(train_sample)} statt {target_sample_size} Zeilen."
        )

    baseline_rows = []
    for key, sum_val in baseline_sum.items():
        cnt = baseline_count[key]
        baseline_rows.append(
            {
                "location_type": key[0],
                "timeslot": key[1],
                "product_id": key[2],
                "baseline_mean": (sum_val / cnt) if cnt else 0.0,
            }
        )
    baseline_table = pd.DataFrame(baseline_rows)

    global_train_mean = global_sum / global_count if global_count else 0.0

    needed_columns = (
        META_COLUMNS
        + CATEGORICAL_FEATURES
        + NUMERIC_FEATURES
        + [TARGET_COLUMN]
        + AUX_COLUMNS
    )

    train_sample = train_sample[needed_columns]
    test_full = test_full[needed_columns]

    return {
        "train_sample": train_sample,
        "test_full": test_full,
        "baseline_table": baseline_table,
        "global_train_mean": global_train_mean,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "target_column": TARGET_COLUMN,
        "meta_columns": META_COLUMNS,
        "train_target_sample_size": target_sample_size,
    }
