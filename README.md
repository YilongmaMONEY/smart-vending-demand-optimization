<<<<<<< HEAD
﻿# Smart-Vending-Simulation + ML-Evaluation

Dieses Projekt erzeugt synthetische, realitaetsnahe Verkaufsdaten fuer Smart-Vending-Automaten (Hamburg-aehnliches Umfeld) und evaluiert ML-Modelle fuer Nachfrageprognose und Produktempfehlung. Alle Daten werden lokal ohne externe APIs erzeugt.

## Setup

Voraussetzungen:
- Python 3.11 (Code ist 3.11-kompatibel; laeuft auch unter 3.12)
- Pakete: `numpy`, `pandas`, `scikit-learn`, `matplotlib`

Installation (falls noetig):

```bash
pip install numpy pandas scikit-learn matplotlib
```

## Run

Im Projektverzeichnis ausfuehren:

```bash
python main.py
```

## Outputs

Nach dem Lauf werden folgende Dateien erstellt:

### `data/`
- `products.csv`
- `locations.csv`
- `weather.csv`
- `sales.csv`
- `sales_sample.xlsx` (genau 50.000 zufaellige Zeilen)

### `outputs/`
- `sim_params.json` (alle Simulationskoeffizienten und Annahmen)
- `forecast_metrics.csv`
- `reco_metrics.csv`
- `clustering_results.csv`
- `summary_tables.csv`
- Plot-PNGs:
  - `sales_heatmap_locationtype_timeslot.png`
  - `category_mix_by_location_type.png`
  - `exotic_share_by_location_type.png`
  - `weather_timeline.png`
  - `top10_products_by_location_type.png`
  - `timeslot_profile_by_location_type.png`
  - `pred_vs_true.png`
  - `reco_metrics.png`
  - `cluster_profiles.png`

## Kurzmethodik

Die Verkaufssimulation nutzt ein **zero-inflated** generatives Modell: zuerst entscheidet ein logistisches Gate, ob ein Kaufereignis ueberhaupt auftritt (viele Nullen). Falls ja, wird die Absatzhoehe ueber eine Gamma-Poisson-Mischung gezogen, was einer Negative-Binomial-artigen Overdispersion entspricht. Dadurch entstehen realistische Nullanteile, Peaks und heterogene Varianz.

`sales.csv` enthaelt neben den beobachteten Verkaeufen auch Simulations-Ground-Truths (`lambda_true`, `p_nonzero_true`) sowie Wetterindikatoren (`is_rainy`, `is_hot_day`, `is_cold_day`). Zentrale Interaktionen sind explizit modelliert, z. B. `gym * healthy_score`, `airport * caffeine`, `rainy * warm_food`, `cold_day * hot_drink` und standortabhaengige Preiselastizitaet.

Auf dem erzeugten Datensatz werden drei Prognosemodelle verglichen (Baseline, PoissonRegressor, HistGradientBoostingRegressor). Das Modelltraining erfolgt auf einer reproduzierbaren, strata-bewussten Train-Stichprobe (`month x timeslot x location_type`, Standard: 500.000 Zeilen), waehrend das Testset vollstaendig bleibt. Top-K-Empfehlungen werden mit `lambda_true` als Ground Truth bewertet (Precision@10, NDCG@10).

## Reproduzierbarkeit

- Fester Seed: `RANDOM_SEED = 42`
- Simulationsannahmen und Koeffizienten: `outputs/sim_params.json`
- Lauf-Fingerprint fuer Vergleich zwischen Runs: `outputs/run_fingerprint.json`
=======
# smart-vending-demand-optimization
>>>>>>> 40e0ef3806a0289eff8cf41cafc11e8e384b3f5e
