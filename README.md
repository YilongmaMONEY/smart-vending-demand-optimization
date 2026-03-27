# Smart Vending Simulation and Demand Optimization

This project generates synthetic, realistic sales data for smart vending machines and evaluates machine learning models for demand forecasting and product recommendation.

The implementation was developed as part of a Bachelor thesis in Computer Science.

---

## Overview

The project simulates a vending environment with context-dependent demand, incorporating factors such as:

- Time of day
- Location type
- Weather conditions
- Product attributes

The goal is to analyze how these factors influence demand and how they can be used to improve assortment decisions.

---

## Methodology

Sales are generated using a **zero-inflated stochastic model**:

- A logistic gate determines whether a purchase occurs (high sparsity)
- If positive, demand is sampled using a Gamma-Poisson mixture  
  (Negative-Binomial-like overdispersion)

This allows realistic modeling of:
- many zero-sales observations
- heterogeneous demand patterns
- context-dependent effects

Key interactions include:
- `gym × healthy_score`
- `airport × caffeine`
- `rainy × warm_food`
- `cold_day × hot_drink`

---

## Machine Learning Models

The following models are implemented and compared:

- Segmented baseline model
- Poisson regression
- HistGradientBoostingRegressor

Evaluation metrics:

- MAE, RMSE (forecasting)
- Precision@10, NDCG@10 (recommendation)

---

## Project Structure
data/
products.csv
locations.csv
weather.csv
sales_sample.xlsx # sample of 50,000 rows

outputs/
forecast_metrics.csv
reco_metrics.csv
clustering_results.csv
summary_tables.csv
plots/

src/
data generation and modeling code


---

## Data

The full dataset (`sales.csv`) is not included due to its size (~800MB).

A representative sample (`sales_sample.xlsx`) is provided instead.

The complete dataset can be made available upon request.

---

## Reproducibility

- Fixed random seed: `RANDOM_SEED = 42`
- Simulation parameters: `outputs/sim_params.json`
- All steps are fully reproducible via the codebase

---

## Usage

Run the full pipeline:

```bash
python main.py