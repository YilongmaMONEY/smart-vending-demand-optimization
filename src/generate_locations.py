"""Erzeugung synthetischer Standortdaten fuer Smart-Vending-Automaten.

Annahmen:
- Pro Standorttyp werden 10 Standorte erzeugt.
- Attribute werden typ-spezifisch aus plausiblen Verteilungen gezogen
  (Hamburg-aehnliches urbanes Umfeld).
- Numerische Praeferenzwerte liegen in [0, 1] und werden mit kleinem
  Rauschen variiert.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import LOCATION_COLUMNS, LOCATION_TYPES, LOCATIONS_PER_TYPE


def _clip01(values: np.ndarray) -> np.ndarray:
    return np.clip(values, 0.0, 1.0)


def generate_locations(rng: np.random.Generator) -> pd.DataFrame:
    """Generiert 70 Standorte mit typischen Standortprofilen.

    Parameters
    ----------
    rng:
        Initialisierter NumPy-Generator zur Reproduzierbarkeit.

    Returns
    -------
    pandas.DataFrame
        Tabelle mit exakt den in ``LOCATION_COLUMNS`` definierten Spalten.
    """

    profiles = {
        "office": {
            "footfall_probs": [0.15, 0.70, 0.15],
            "dwell_probs": [0.20, 0.65, 0.15],
            "night_prob": 0.05,
            "price_sensitivity": (0.62, 0.08),
            "health_preference": (0.45, 0.10),
            "exotic_openness": (0.38, 0.10),
        },
        "university": {
            "footfall_probs": [0.05, 0.55, 0.40],
            "dwell_probs": [0.20, 0.65, 0.15],
            "night_prob": 0.20,
            "price_sensitivity": (0.68, 0.08),
            "health_preference": (0.50, 0.10),
            "exotic_openness": (0.62, 0.10),
        },
        "hospital": {
            "footfall_probs": [0.15, 0.65, 0.20],
            "dwell_probs": [0.10, 0.30, 0.60],
            "night_prob": 0.70,
            "price_sensitivity": (0.52, 0.10),
            "health_preference": (0.78, 0.08),
            "exotic_openness": (0.34, 0.10),
        },
        "hotel": {
            "footfall_probs": [0.20, 0.60, 0.20],
            "dwell_probs": [0.15, 0.45, 0.40],
            "night_prob": 0.55,
            "price_sensitivity": (0.44, 0.10),
            "health_preference": (0.48, 0.12),
            "exotic_openness": (0.52, 0.10),
        },
        "gym": {
            "footfall_probs": [0.10, 0.75, 0.15],
            "dwell_probs": [0.30, 0.55, 0.15],
            "night_prob": 0.25,
            "price_sensitivity": (0.58, 0.08),
            "health_preference": (0.80, 0.07),
            "exotic_openness": (0.46, 0.10),
        },
        "mall": {
            "footfall_probs": [0.05, 0.30, 0.65],
            "dwell_probs": [0.20, 0.50, 0.30],
            "night_prob": 0.15,
            "price_sensitivity": (0.55, 0.09),
            "health_preference": (0.40, 0.10),
            "exotic_openness": (0.66, 0.10),
        },
        "airport": {
            "footfall_probs": [0.00, 0.15, 0.85],
            "dwell_probs": [0.05, 0.25, 0.70],
            "night_prob": 0.95,
            "price_sensitivity": (0.35, 0.08),
            "health_preference": (0.47, 0.10),
            "exotic_openness": (0.80, 0.08),
        },
    }

    footfall_levels = ["low", "med", "high"]
    dwell_levels = ["short", "med", "long"]

    rows = []
    running_id = 1

    for location_type in LOCATION_TYPES:
        profile = profiles[location_type]
        for _ in range(LOCATIONS_PER_TYPE):
            footfall = rng.choice(footfall_levels, p=profile["footfall_probs"])
            dwell = rng.choice(dwell_levels, p=profile["dwell_probs"])
            night_available = int(rng.random() < profile["night_prob"])

            price_mean, price_std = profile["price_sensitivity"]
            health_mean, health_std = profile["health_preference"]
            exotic_mean, exotic_std = profile["exotic_openness"]

            price_sensitivity = float(_clip01(np.array([rng.normal(price_mean, price_std)]))[0])
            health_preference = float(_clip01(np.array([rng.normal(health_mean, health_std)]))[0])
            exotic_openness = float(_clip01(np.array([rng.normal(exotic_mean, exotic_std)]))[0])

            rows.append(
                {
                    "location_id": f"L{running_id:03d}",
                    "location_type": location_type,
                    "footfall_level": footfall,
                    "dwell_time_level": dwell,
                    "openness_hours_profile": f"night_{night_available}",
                    "price_sensitivity": round(price_sensitivity, 3),
                    "health_preference": round(health_preference, 3),
                    "exotic_openness": round(exotic_openness, 3),
                }
            )
            running_id += 1

    df = pd.DataFrame(rows)
    return df[LOCATION_COLUMNS]
