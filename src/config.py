"""Zentrale Konfiguration fuer die Smart-Vending-Simulation.

Annahmen:
- Reproduzierbarkeit erfolgt ueber RANDOM_SEED = 42.
- Der Datumsbereich ist fix auf 01.04.2025 bis 31.03.2026 gesetzt.
- Simulationskoeffizienten sind bewusst heuristisch kalibriert, um
  realistische Nullanteile (Zero-Inflation), Overdispersion und Peaks
  fuer bestimmte Standort-Zeit-Konstellationen zu erzeugen.
"""

from __future__ import annotations

from dataclasses import dataclass


RANDOM_SEED = 42
START_DATE = "2025-04-01"
END_DATE = "2026-03-31"

TRAIN_END_DATE = "2026-01-31"
TEST_START_DATE = "2026-02-01"

TIMESLOTS = ["morning", "midday", "evening", "night"]
TIMESLOT_HOURS = {
    "morning": "06-11",
    "midday": "11-15",
    "evening": "15-20",
    "night": "20-06",
}

LOCATION_TYPES = ["office", "university", "hospital", "hotel", "gym", "mall", "airport"]
LOCATIONS_PER_TYPE = 10

N_DRINKS = 40
N_SNACKS = 40
N_PRODUCTS = N_DRINKS + N_SNACKS

ML_TRAIN_SAMPLE_SIZE = 500_000

FOOTFALL_MAP = {"low": 0, "med": 1, "high": 2}
DWELL_MAP = {"short": 0, "med": 1, "long": 2}

SALES_COLUMNS = [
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
    "day_of_week",
    "month",
    "week_of_year",
    "temp_c",
    "precipitation_mm",
    "is_rainy",
    "is_hot_day",
    "is_cold_day",
    "lambda_true",
    "p_nonzero_true",
]

PRODUCT_COLUMNS = [
    "product_id",
    "name",
    "category",
    "subcategory",
    "exotic_flag",
    "healthy_score",
    "price_eur",
    "caffeine_flag",
    "warm_food_flag",
    "sugar_level",
    "brand_type",
    "is_hot_drink",
    "is_water",
    "is_energy",
    "salt_level",
]

LOCATION_COLUMNS = [
    "location_id",
    "location_type",
    "footfall_level",
    "dwell_time_level",
    "openness_hours_profile",
    "price_sensitivity",
    "health_preference",
    "exotic_openness",
]

WEATHER_COLUMNS = ["date", "temp_c", "precipitation_mm", "is_rainy", "is_hot_day", "is_cold_day"]

SIM_PARAMS = {
    "seed": RANDOM_SEED,
    "distribution": {
        "type": "zero_inflated_negative_binomial_gamma_poisson",
        "dispersion_k": 2.4,
        "lambda_min": 0.03,
        "lambda_max": 25.0,
    },
    "gate": {
        "intercept": -1.95,
        "location_type": {
            "office": -0.20,
            "university": 0.10,
            "hospital": 0.02,
            "hotel": -0.08,
            "gym": -0.10,
            "mall": 0.28,
            "airport": 0.38,
        },
        "timeslot": {
            "morning": 0.12,
            "midday": 0.18,
            "evening": 0.15,
            "night": -0.32,
        },
        "weekend": 0.07,
        "temp_c": 0.008,
        "precipitation_mm": -0.03,
        "price_effect": -0.19,
        "healthy_score": 0.15,
        "exotic_flag": 0.10,
        "caffeine_flag": 0.08,
    },
    "lambda": {
        "intercept": -1.20,
        "location_type": {
            "office": -0.16,
            "university": 0.06,
            "hospital": -0.04,
            "hotel": -0.10,
            "gym": -0.06,
            "mall": 0.25,
            "airport": 0.37,
        },
        "timeslot": {
            "morning": 0.12,
            "midday": 0.16,
            "evening": 0.22,
            "night": -0.28,
        },
        "weekend": 0.10,
        "month": {
            "1": -0.02,
            "2": -0.01,
            "3": 0.00,
            "4": 0.02,
            "5": 0.03,
            "6": 0.05,
            "7": 0.06,
            "8": 0.05,
            "9": 0.03,
            "10": 0.01,
            "11": -0.01,
            "12": 0.00,
        },
        "temp_c": 0.012,
        "precipitation_mm": -0.022,
        "price_effect": -0.31,
        "price_sensitivity_alpha": 0.90,
        "healthy_score": 0.28,
        "exotic_flag": 0.22,
        "exotic_openness_alpha": 0.75,
        "health_preference_alpha": 0.45,
        "brand_niche": -0.05,
    },
    "interactions": {
        "gym_healthy": 0.35,
        "gym_healthy_evening_extra": 0.20,
        "university_instant_midday": 0.48,
        "university_instant_evening": 0.56,
        "hospital_low_sugar_weekday": 0.42,
        "airport_caffeine_morning": 0.58,
        "airport_caffeine_night": 0.68,
        "airport_energy_morning": 0.50,
        "airport_energy_night": 0.62,
        "hotel_hot_drink_morning": 0.72,
        "mall_candy_chips_evening": 0.62,
        "mall_candy_chips_weekend_extra": 0.36,
        "rainy_warm_food": 0.52,
        "cold_day_hot_drink": 0.58,
        "hot_day_cold_drinks": 0.47,
        "exotic_location_bonus": {
            "airport": 0.20,
            "mall": 0.16,
            "university": 0.14,
        },
    },
    "encodings": {
        "footfall_map": FOOTFALL_MAP,
        "dwell_map": DWELL_MAP,
        "timeslots": TIMESLOTS,
    },
}


@dataclass(frozen=True)
class Paths:
    """Datei- und Ordnerpfade fuer alle Artefakte."""

    data_dir: str = "data"
    outputs_dir: str = "outputs"
    products_csv: str = "data/products.csv"
    locations_csv: str = "data/locations.csv"
    weather_csv: str = "data/weather.csv"
    sales_csv: str = "data/sales.csv"
    sales_sample_xlsx: str = "data/sales_sample.xlsx"
    sim_params_json: str = "outputs/sim_params.json"
