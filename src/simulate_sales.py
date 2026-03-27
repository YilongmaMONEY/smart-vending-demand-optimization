"""Simulation von Verkaufsdaten mit Zero-Inflation und Overdispersion.

Methodik:
- Zuerst wird ueber ein logistisches Gate die Wahrscheinlichkeit fuer einen
  Nicht-Null-Verkauf modelliert (Zero-Inflation).
- Bei Nicht-Null wird die Absatzhoehe ueber eine Gamma-Poisson-Mischung
  gezogen (Negative-Binomial-artige Overdispersion).

Wissenschaftliche Annahmen:
- Kontext (Standorttyp, Timeslot, Wetter, Preis, Produktattribute) wirkt
  sowohl auf das Kauf-Gate als auch auf die Intensitaet.
- Interaktionsterme bilden domain-spezifische Effekte nach (z. B.
  gym*healthy, airport*caffeine, rainy*warm_food).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

from src.config import SALES_COLUMNS, TIMESLOTS


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x))


def simulate_sales(
    products: pd.DataFrame,
    locations: pd.DataFrame,
    weather: pd.DataFrame,
    sim_params: dict[str, Any],
    output_csv_path: str,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Erzeugt ``sales.csv`` und liefert aggregierte Strukturen fuer Analyse/ML.

    Parameters
    ----------
    products:
        Produkttabelle mit allen simulierten Attributen.
    locations:
        Standorttabelle mit standortspezifischen Parametern.
    weather:
        Tageswetter fuer den Simulationszeitraum.
    sim_params:
        Konfigurationsdict mit Koeffizienten fuer Gate/Lambda.
    output_csv_path:
        Zielpfad fuer den zeilenweisen CSV-Export.
    rng:
        Reproduzierbarer NumPy-Zufallsgenerator.

    Returns
    -------
    dict
        Enthaltet globale Kennzahlen und aggregierte Tabellen
        (fuer Plots, Clusterprofiling und Summary-Exports).
    """

    gate_params = sim_params["gate"]
    lam_params = sim_params["lambda"]
    inter = sim_params["interactions"]
    dist = sim_params["distribution"]

    n_locs = len(locations)
    n_prods = len(products)
    rows_per_chunk = n_locs * n_prods

    loc_idx = np.repeat(np.arange(n_locs), n_prods)
    prod_idx = np.tile(np.arange(n_prods), n_locs)

    location_ids = locations["location_id"].to_numpy()[loc_idx]
    location_types = locations["location_type"].to_numpy()[loc_idx]
    price_sensitivity = locations["price_sensitivity"].to_numpy(dtype=float)[loc_idx]
    health_preference = locations["health_preference"].to_numpy(dtype=float)[loc_idx]
    exotic_openness = locations["exotic_openness"].to_numpy(dtype=float)[loc_idx]

    product_ids = products["product_id"].to_numpy()[prod_idx]
    categories = products["category"].to_numpy()[prod_idx]
    subcategories = products["subcategory"].to_numpy()[prod_idx]
    price = products["price_eur"].to_numpy(dtype=float)[prod_idx]
    healthy = products["healthy_score"].to_numpy(dtype=float)[prod_idx]
    exotic = products["exotic_flag"].to_numpy(dtype=float)[prod_idx]
    caffeine = products["caffeine_flag"].to_numpy(dtype=float)[prod_idx]
    warm_food = products["warm_food_flag"].to_numpy(dtype=float)[prod_idx]
    sugar = products["sugar_level"].to_numpy(dtype=float)[prod_idx]
    brand_type = products["brand_type"].to_numpy()[prod_idx]
    is_hot_drink = products["is_hot_drink"].to_numpy(dtype=float)[prod_idx]
    is_energy = products["is_energy"].to_numpy(dtype=float)[prod_idx]

    is_low_sugar = (sugar <= 0.25).astype(float)
    is_instant_meal = (subcategories == "instant_meal").astype(float)
    is_candy_or_chips = np.isin(subcategories, ["candy", "chips"]).astype(float)
    is_cold_drink = np.isin(subcategories, ["water", "juice", "soda"]).astype(float)
    is_niche = (brand_type == "niche").astype(float)

    location_effect_gate = np.array([gate_params["location_type"][lt] for lt in location_types], dtype=float)
    location_effect_lam = np.array([lam_params["location_type"][lt] for lt in location_types], dtype=float)

    # Aggregatoren
    heatmap_sum = defaultdict(float)
    heatmap_count = defaultdict(int)
    category_sum = defaultdict(float)
    exotic_sum = defaultdict(float)
    top_product_sum = defaultdict(float)

    loc_slot_sum = defaultdict(float)
    loc_category_sum = defaultdict(float)
    loc_exotic_sum = defaultdict(float)
    loc_total_sum = defaultdict(float)
    loc_weighted_price_sum = defaultdict(float)
    loc_weighted_healthy_sum = defaultdict(float)

    location_total_sales = defaultdict(float)
    product_total_sales = defaultdict(float)

    total_rows = 0
    total_zero = 0
    total_units = 0.0

    first_write = True

    weather_local = weather.copy()
    weather_local["date"] = pd.to_datetime(weather_local["date"])

    for _, wrow in weather_local.iterrows():
        current_date = wrow["date"]
        temp_c = float(wrow["temp_c"])
        precipitation_mm = float(wrow["precipitation_mm"])
        is_rainy = float(wrow["is_rainy"])
        is_hot_day = float(wrow["is_hot_day"])
        is_cold_day = float(wrow["is_cold_day"])

        day_of_week = int(current_date.dayofweek)
        weekday_flag = int(day_of_week < 5)
        weekend_flag = 1 - weekday_flag
        month = int(current_date.month)
        week_of_year = int(current_date.isocalendar().week)
        month_effect = float(lam_params["month"][str(month)])

        for slot in TIMESLOTS:
            slot_gate = gate_params["timeslot"][slot]
            slot_lam = lam_params["timeslot"][slot]

            z = (
                gate_params["intercept"]
                + location_effect_gate
                + slot_gate
                + gate_params["weekend"] * weekend_flag
                + gate_params["temp_c"] * temp_c
                + gate_params["precipitation_mm"] * precipitation_mm
                + gate_params["price_effect"] * price * (1.0 + 0.55 * price_sensitivity)
                + gate_params["healthy_score"] * healthy * (1.0 + 0.2 * health_preference)
                + gate_params["exotic_flag"] * exotic * (1.0 + 0.25 * exotic_openness)
                + gate_params["caffeine_flag"] * caffeine
                + 0.05 * month_effect
            )

            log_lambda = (
                lam_params["intercept"]
                + location_effect_lam
                + slot_lam
                + lam_params["weekend"] * weekend_flag
                + month_effect
                + lam_params["temp_c"] * temp_c
                + lam_params["precipitation_mm"] * precipitation_mm
                + lam_params["price_effect"] * price * (1.0 + lam_params["price_sensitivity_alpha"] * price_sensitivity)
                + lam_params["healthy_score"] * healthy * (1.0 + lam_params["health_preference_alpha"] * health_preference)
                + lam_params["exotic_flag"] * exotic * (1.0 + lam_params["exotic_openness_alpha"] * exotic_openness)
                + lam_params["brand_niche"] * is_niche
            )

            # Interaktionen
            is_gym = (location_types == "gym").astype(float)
            is_university = (location_types == "university").astype(float)
            is_hospital = (location_types == "hospital").astype(float)
            is_airport = (location_types == "airport").astype(float)
            is_hotel = (location_types == "hotel").astype(float)
            is_mall = (location_types == "mall").astype(float)

            if slot == "evening":
                log_lambda += is_gym * healthy * (
                    inter["gym_healthy"] + inter["gym_healthy_evening_extra"]
                )
            else:
                log_lambda += is_gym * healthy * inter["gym_healthy"]

            if slot == "midday":
                log_lambda += is_university * is_instant_meal * inter["university_instant_midday"]
            if slot == "evening":
                log_lambda += is_university * is_instant_meal * inter["university_instant_evening"]

            log_lambda += (
                is_hospital
                * is_low_sugar
                * weekday_flag
                * inter["hospital_low_sugar_weekday"]
            )

            if slot == "morning":
                log_lambda += is_airport * caffeine * inter["airport_caffeine_morning"]
                log_lambda += is_airport * is_energy * inter["airport_energy_morning"]
                log_lambda += is_hotel * is_hot_drink * inter["hotel_hot_drink_morning"]
            if slot == "night":
                log_lambda += is_airport * caffeine * inter["airport_caffeine_night"]
                log_lambda += is_airport * is_energy * inter["airport_energy_night"]

            if slot == "evening":
                mall_bonus = inter["mall_candy_chips_evening"]
                if weekend_flag == 1:
                    mall_bonus += inter["mall_candy_chips_weekend_extra"]
                log_lambda += is_mall * is_candy_or_chips * mall_bonus

            log_lambda += is_rainy * warm_food * inter["rainy_warm_food"]
            log_lambda += is_cold_day * is_hot_drink * inter["cold_day_hot_drink"]
            log_lambda += is_hot_day * is_cold_drink * inter["hot_day_cold_drinks"]

            exotic_loc_bonus = np.zeros(rows_per_chunk, dtype=float)
            for lt_name, bonus in inter["exotic_location_bonus"].items():
                exotic_loc_bonus += (location_types == lt_name).astype(float) * bonus
            log_lambda += exotic * exotic_loc_bonus * (0.6 + 0.4 * exotic_openness)

            # Gate bekommt eine mildere Version zentraler Interaktionen.
            z += 0.22 * (log_lambda - np.mean(log_lambda))

            p_nonzero = _sigmoid(z)
            draw_nonzero = rng.random(rows_per_chunk) < p_nonzero

            lam = np.exp(np.clip(log_lambda, -6.0, 6.0))
            lam = np.clip(lam, dist["lambda_min"], dist["lambda_max"])
            counts = np.zeros(rows_per_chunk, dtype=np.int32)

            if np.any(draw_nonzero):
                idx = np.where(draw_nonzero)[0]
                lam_nz = lam[idx]
                k = float(dist["dispersion_k"])
                gamma_draw = rng.gamma(shape=k, scale=lam_nz / k)
                counts[idx] = rng.poisson(gamma_draw).astype(np.int32)

            sales_chunk = pd.DataFrame(
                {
                    "date": np.full(rows_per_chunk, current_date),
                    "timeslot": np.full(rows_per_chunk, slot),
                    "location_id": location_ids,
                    "product_id": product_ids,
                    "sales_count": counts,
                    "location_type": location_types,
                    "category": categories,
                    "subcategory": subcategories,
                    "price_eur": price,
                    "healthy_score": healthy,
                    "exotic_flag": exotic.astype(int),
                    "caffeine_flag": caffeine.astype(int),
                    "warm_food_flag": warm_food.astype(int),
                    "weekday_flag": np.full(rows_per_chunk, weekday_flag),
                    "day_of_week": np.full(rows_per_chunk, day_of_week),
                    "month": np.full(rows_per_chunk, month),
                    "week_of_year": np.full(rows_per_chunk, week_of_year),
                    "temp_c": np.full(rows_per_chunk, temp_c),
                    "precipitation_mm": np.full(rows_per_chunk, precipitation_mm),
                    "is_rainy": np.full(rows_per_chunk, int(is_rainy)),
                    "is_hot_day": np.full(rows_per_chunk, int(is_hot_day)),
                    "is_cold_day": np.full(rows_per_chunk, int(is_cold_day)),
                    "lambda_true": np.round(lam, 6),
                    "p_nonzero_true": np.round(p_nonzero, 6),
                }
            )

            sales_chunk = sales_chunk[SALES_COLUMNS]
            sales_chunk.to_csv(
                output_csv_path,
                mode="w" if first_write else "a",
                header=first_write,
                index=False,
            )
            first_write = False

            total_rows += rows_per_chunk
            total_zero += int((counts == 0).sum())
            total_units += float(counts.sum())

            chunk_positive = sales_chunk[sales_chunk["sales_count"] > 0]

            # Mean-Heatmap (Summe + Zeilenanzahl)
            for lt in np.unique(location_types):
                key = (lt, slot)
                mask_lt = location_types == lt
                heatmap_sum[key] += float(counts[mask_lt].sum())
                heatmap_count[key] += int(mask_lt.sum())

            if not chunk_positive.empty:
                grp_cat = chunk_positive.groupby(["location_type", "category"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_cat.items():
                    category_sum[key] += float(val)

                grp_exotic = chunk_positive.groupby(["location_type", "exotic_flag"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_exotic.items():
                    exotic_sum[key] += float(val)

                grp_top = chunk_positive.groupby(["location_type", "product_id"], observed=True)[
                    "sales_count"
                ].sum()
                for (lt, pid), val in grp_top.items():
                    key = (lt, pid)
                    top_product_sum[key] += float(val)

                grp_loc_slot = chunk_positive.groupby(["location_id", "timeslot"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_loc_slot.items():
                    loc_slot_sum[key] += float(val)

                grp_loc_cat = chunk_positive.groupby(["location_id", "category"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_loc_cat.items():
                    loc_category_sum[key] += float(val)

                grp_loc_exotic = chunk_positive.groupby(["location_id", "exotic_flag"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_loc_exotic.items():
                    loc_exotic_sum[key] += float(val)

                grp_loc_total = chunk_positive.groupby(["location_id", "location_type"], observed=True)[
                    "sales_count"
                ].sum()
                for key, val in grp_loc_total.items():
                    loc_total_sum[key] += float(val)
                    location_total_sales[key] += float(val)

                grp_prod_total = chunk_positive.groupby(["product_id"], observed=True)["sales_count"].sum()
                for key, val in grp_prod_total.items():
                    product_total_sales[key] += float(val)

                w_price = (chunk_positive["sales_count"] * chunk_positive["price_eur"]).groupby(
                    chunk_positive["location_id"], observed=True
                ).sum()
                for key, val in w_price.items():
                    loc_weighted_price_sum[key] += float(val)

                w_healthy = (
                    chunk_positive["sales_count"] * chunk_positive["healthy_score"]
                ).groupby(chunk_positive["location_id"], observed=True).sum()
                for key, val in w_healthy.items():
                    loc_weighted_healthy_sum[key] += float(val)

                sold_units = chunk_positive.groupby("location_id", observed=True)["sales_count"].sum()
                for key, val in sold_units.items():
                    loc_total_sum[(key, "_all")] += float(val)

    # Aufbau aggregierter DataFrames
    heatmap_rows = []
    for (lt, slot), sum_sales in heatmap_sum.items():
        cnt = heatmap_count[(lt, slot)]
        heatmap_rows.append(
            {
                "location_type": lt,
                "timeslot": slot,
                "sum_sales": sum_sales,
                "row_count": cnt,
                "mean_sales": (sum_sales / cnt) if cnt else 0.0,
            }
        )
    heatmap_df = pd.DataFrame(heatmap_rows)

    category_df = pd.DataFrame(
        [
            {"location_type": k[0], "category": k[1], "sales_sum": v}
            for k, v in category_sum.items()
        ]
    )

    exotic_df = pd.DataFrame(
        [
            {"location_type": k[0], "exotic_flag": int(k[1]), "sales_sum": v}
            for k, v in exotic_sum.items()
        ]
    )

    top_rows = []
    product_name_map = products.set_index("product_id")["name"].to_dict()
    for (lt, pid), val in top_product_sum.items():
        top_rows.append(
            {
                "location_type": lt,
                "product_id": pid,
                "name": product_name_map.get(pid, pid),
                "sales_sum": val,
            }
        )
    top_products_df = pd.DataFrame(top_rows)

    # Standortprofile fuer Clustering
    profile_rows = []
    location_type_map = locations.set_index("location_id")["location_type"].to_dict()
    for lid in locations["location_id"]:
        total = float(loc_total_sum.get((lid, "_all"), 0.0))
        if total <= 0:
            total = 1.0

        slot_values = {slot: float(loc_slot_sum.get((lid, slot), 0.0)) for slot in TIMESLOTS}
        drink = float(loc_category_sum.get((lid, "drink"), 0.0))
        snack = float(loc_category_sum.get((lid, "snack"), 0.0))
        exotic_sold = float(loc_exotic_sum.get((lid, 1), 0.0))

        avg_price = float(loc_weighted_price_sum.get(lid, 0.0) / total)
        avg_healthy = float(loc_weighted_healthy_sum.get(lid, 0.0) / total)

        profile_rows.append(
            {
                "location_id": lid,
                "location_type": location_type_map[lid],
                "slot_share_morning": slot_values["morning"] / total,
                "slot_share_midday": slot_values["midday"] / total,
                "slot_share_evening": slot_values["evening"] / total,
                "slot_share_night": slot_values["night"] / total,
                "drink_share": drink / total,
                "snack_share": snack / total,
                "exotic_share": exotic_sold / total,
                "avg_price_sold": avg_price,
                "avg_healthy_sold": avg_healthy,
                "total_units": total,
            }
        )
    location_profile_df = pd.DataFrame(profile_rows)

    location_totals_df = pd.DataFrame(
        [
            {"location_id": k[0], "location_type": k[1], "sales_sum": v}
            for k, v in location_total_sales.items()
        ]
    )
    product_totals_df = pd.DataFrame(
        [
            {"product_id": k, "name": product_name_map.get(k, k), "sales_sum": v}
            for k, v in product_total_sales.items()
        ]
    )

    return {
        "total_rows": int(total_rows),
        "zero_rows": int(total_zero),
        "zero_share": float(total_zero / total_rows) if total_rows else 0.0,
        "total_units": float(total_units),
        "heatmap": heatmap_df,
        "category_mix": category_df,
        "exotic_share": exotic_df,
        "top_products": top_products_df,
        "location_profile": location_profile_df,
        "location_totals": location_totals_df,
        "product_totals": product_totals_df,
    }
