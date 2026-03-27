"""Erzeugung synthetischer Wetterdaten (Norddeutschland-Charakter).

Annahmen:
- Temperatur folgt einer saisonalen Sinuskurve plus Zufallsrauschen.
- Niederschlag ist in Herbst/Winter wahrscheinlicher.
- Viele Tage haben 0 mm Niederschlag; positive Niederschlaege folgen
  einer rechtsschiefen Verteilung (Gamma).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import END_DATE, START_DATE, WEATHER_COLUMNS


def generate_weather(rng: np.random.Generator) -> pd.DataFrame:
    """Generiert taegliche Wetterdaten fuer den gesamten Simulationszeitraum."""

    dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
    day_idx = np.arange(len(dates))

    # Saisonaler Verlauf: etwas staerkere Sommerwaerme fuer sichtbare Hot-Day-Effekte.
    seasonal = 11.2 + 10.6 * np.sin(2 * np.pi * (day_idx - 82) / len(dates))
    noise = rng.normal(0.0, 2.7, size=len(dates))
    temp_c = np.clip(seasonal + noise, -4.5, 32.0)

    rain_prob_by_month = {
        1: 0.56,
        2: 0.52,
        3: 0.45,
        4: 0.39,
        5: 0.37,
        6: 0.34,
        7: 0.33,
        8: 0.36,
        9: 0.43,
        10: 0.50,
        11: 0.57,
        12: 0.59,
    }

    precipitation = np.zeros(len(dates), dtype=float)
    months = dates.month.to_numpy()
    for i, month in enumerate(months):
        if rng.random() < rain_prob_by_month[int(month)]:
            precipitation[i] = float(rng.gamma(shape=1.4, scale=2.6))
        else:
            precipitation[i] = 0.0

    precipitation = np.clip(precipitation, 0.0, 26.0)

    df = pd.DataFrame(
        {
            "date": dates,
            "temp_c": np.round(temp_c, 2),
            "precipitation_mm": np.round(precipitation, 2),
        }
    )
    df["is_rainy"] = (df["precipitation_mm"] > 0.5).astype(int)
    df["is_hot_day"] = (df["temp_c"] >= 25.0).astype(int)
    df["is_cold_day"] = (df["temp_c"] <= 2.0).astype(int)

    # Mindestens einige Hot Days sicherstellen (ziel: 5-20 pro Jahr).
    hot_count = int(df["is_hot_day"].sum())
    if hot_count < 5:
        summer_mask = df["date"].dt.month.isin([6, 7, 8])
        candidates = df.loc[summer_mask & (df["is_hot_day"] == 0)].index.to_numpy()
        if candidates.size > 0:
            promote_n = int(min(5 - hot_count, candidates.size))
            promote_idx = rng.choice(candidates, size=promote_n, replace=False)
            boosted = rng.uniform(25.2, 29.8, size=promote_n)
            df.loc[promote_idx, "temp_c"] = np.round(boosted, 2)
            df["is_hot_day"] = (df["temp_c"] >= 25.0).astype(int)

    hot_count = int(df["is_hot_day"].sum())
    cold_count = int(df["is_cold_day"].sum())
    rainy_count = int(df["is_rainy"].sum())

    print(
        "[Wetter-QA] "
        f"temp_c min={df['temp_c'].min():.2f}, "
        f"max={df['temp_c'].max():.2f}, "
        f"mean={df['temp_c'].mean():.2f}, "
        f"is_hot_day={hot_count}, "
        f"is_cold_day={cold_count}, "
        f"is_rainy={rainy_count}"
    )

    return df[WEATHER_COLUMNS]
