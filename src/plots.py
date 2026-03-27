"""Plot- und Tabellenerzeugung fuer deskriptive Analyse und ML-Evaluation."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import LOCATION_TYPES, TIMESLOTS


def plot_sales_heatmap(heatmap_df: pd.DataFrame, output_path: str) -> None:
    pivot = (
        heatmap_df.pivot(index="location_type", columns="timeslot", values="mean_sales")
        .reindex(index=LOCATION_TYPES, columns=TIMESLOTS)
        .fillna(0.0)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.to_numpy(), cmap="YlOrRd", aspect="auto")
    ax.set_xticks(np.arange(len(TIMESLOTS)))
    ax.set_xticklabels(TIMESLOTS)
    ax.set_yticks(np.arange(len(LOCATION_TYPES)))
    ax.set_yticklabels(LOCATION_TYPES)
    ax.set_title("Mittlerer Absatz je Standorttyp und Timeslot")
    ax.set_xlabel("Timeslot")
    ax.set_ylabel("Standorttyp")

    for i in range(len(LOCATION_TYPES)):
        for j in range(len(TIMESLOTS)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean sales_count")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_category_mix(category_df: pd.DataFrame, output_path: str) -> None:
    pivot = (
        category_df.pivot(index="location_type", columns="category", values="sales_sum")
        .reindex(index=LOCATION_TYPES)
        .fillna(0.0)
    )
    shares = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(shares.index))
    drink = shares.get("drink", pd.Series(0, index=shares.index)).to_numpy()
    snack = shares.get("snack", pd.Series(0, index=shares.index)).to_numpy()

    ax.bar(x, drink, label="Drinks", color="#1f77b4")
    ax.bar(x, snack, bottom=drink, label="Snacks", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(shares.index, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Anteil am Absatz")
    ax.set_title("Kategorie-Mix je Standorttyp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_exotic_share(exotic_df: pd.DataFrame, output_path: str) -> None:
    pivot = (
        exotic_df.pivot(index="location_type", columns="exotic_flag", values="sales_sum")
        .reindex(index=LOCATION_TYPES)
        .fillna(0.0)
    )
    shares = pivot.div(pivot.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    non_exotic = shares.get(0, pd.Series(0, index=shares.index)).to_numpy()
    exotic = shares.get(1, pd.Series(0, index=shares.index)).to_numpy()
    x = np.arange(len(shares.index))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x, non_exotic, label="Non-Exotic", color="#9ecae1")
    ax.bar(x, exotic, bottom=non_exotic, label="Exotic", color="#3182bd")
    ax.set_xticks(x)
    ax.set_xticklabels(shares.index, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Anteil am Absatz")
    ax.set_title("Exotic Share je Standorttyp")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_weather_timeline(weather_df: pd.DataFrame, output_path: str) -> None:
    data = weather_df.copy()
    data["date"] = pd.to_datetime(data["date"])

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.plot(data["date"], data["temp_c"], color="#d62728", label="Temperatur (C)")
    ax1.set_ylabel("Temperatur (C)", color="#d62728")
    ax1.tick_params(axis="y", labelcolor="#d62728")

    ax2 = ax1.twinx()
    ax2.bar(data["date"], data["precipitation_mm"], color="#1f77b4", alpha=0.35, label="Niederschlag (mm)")
    ax2.set_ylabel("Niederschlag (mm)", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")

    ax1.set_title("Wetterverlauf: Temperatur und Niederschlag")
    ax1.set_xlabel("Datum")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def export_and_plot_top10_products_by_location_type(
    top_products_df: pd.DataFrame,
    output_csv: str,
    output_png: str,
) -> pd.DataFrame:
    ranked = top_products_df.sort_values(["location_type", "sales_sum"], ascending=[True, False]).copy()
    ranked["rank"] = ranked.groupby("location_type").cumcount() + 1
    top10 = ranked[ranked["rank"] <= 10].copy()
    top10.to_csv(output_csv, index=False)

    n_types = top10["location_type"].nunique()
    ncols = 2
    nrows = int(math.ceil(n_types / ncols))

    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(14, 3.6 * nrows), squeeze=False)
    for i, location_type in enumerate(LOCATION_TYPES):
        row, col = divmod(i, ncols)
        ax = axes[row][col]
        subset = top10[top10["location_type"] == location_type].sort_values("sales_sum", ascending=True)
        if subset.empty:
            ax.axis("off")
            continue
        ax.barh(subset["name"], subset["sales_sum"], color="#2ca02c")
        ax.set_title(f"Top-10 Produkte: {location_type}")
        ax.set_xlabel("Absatz")

    # Uebrige Subplots deaktivieren.
    for j in range(len(LOCATION_TYPES), nrows * ncols):
        row, col = divmod(j, ncols)
        axes[row][col].axis("off")

    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)

    return top10


def plot_timeslot_profile(heatmap_df: pd.DataFrame, output_path: str) -> None:
    pivot = (
        heatmap_df.pivot(index="location_type", columns="timeslot", values="mean_sales")
        .reindex(index=LOCATION_TYPES, columns=TIMESLOTS)
        .fillna(0.0)
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(TIMESLOTS))
    for lt in LOCATION_TYPES:
        ax.plot(x, pivot.loc[lt].to_numpy(), marker="o", label=lt)

    ax.set_xticks(x)
    ax.set_xticklabels(TIMESLOTS)
    ax.set_ylabel("Mean sales_count")
    ax.set_title("Absatzprofil je Standorttyp ueber Timeslots")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_additional_sales_plots_and_metrics(
    sales_csv_path: str,
    output_dir: str,
    chunksize: int = 250_000,
) -> dict[str, pd.DataFrame]:
    """Erstellt zusaetzliche aggregierte Plots fuer die Arbeit.

    Erstellt:
    - daily_total_sales_by_location_type.png
    - daily_sales_distribution_by_location_type.png
    - total_sales_by_location_type_timeslot.png
    - zero_share_by_location_type.png
    """

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    daily_sum = defaultdict(float)
    slot_sum = defaultdict(float)
    zero_count = defaultdict(int)
    row_count = defaultdict(int)
    units_sum = defaultdict(float)

    usecols = ["date", "location_type", "timeslot", "sales_count"]
    for chunk in pd.read_csv(sales_csv_path, usecols=usecols, chunksize=chunksize):
        grp_daily = chunk.groupby(["date", "location_type"], observed=True)["sales_count"].sum()
        for key, value in grp_daily.items():
            daily_sum[(str(key[0]), str(key[1]))] += float(value)

        grp_slot = chunk.groupby(["location_type", "timeslot"], observed=True)["sales_count"].sum()
        for key, value in grp_slot.items():
            slot_sum[(str(key[0]), str(key[1]))] += float(value)

        for lt, lt_chunk in chunk.groupby("location_type", observed=True):
            arr = lt_chunk["sales_count"].to_numpy()
            zero_count[str(lt)] += int((arr == 0).sum())
            row_count[str(lt)] += int(arr.size)
            units_sum[str(lt)] += float(arr.sum())

    daily_df = pd.DataFrame(
        [
            {"date": k[0], "location_type": k[1], "total_sales": v}
            for k, v in daily_sum.items()
        ]
    )
    daily_df["date"] = pd.to_datetime(daily_df["date"])
    daily_df = daily_df.sort_values(["date", "location_type"]).reset_index(drop=True)

    slot_df = pd.DataFrame(
        [
            {"location_type": k[0], "timeslot": k[1], "total_sales": v}
            for k, v in slot_sum.items()
        ]
    )

    zero_rows = []
    for lt in LOCATION_TYPES:
        zc = int(zero_count.get(lt, 0))
        rc = int(row_count.get(lt, 0))
        units = float(units_sum.get(lt, 0.0))
        zero_rows.append(
            {
                "location_type": lt,
                "zero_rows": zc,
                "total_rows": rc,
                "zero_share": (zc / rc) if rc else np.nan,
                "total_units_sold": units,
            }
        )
    zero_df = pd.DataFrame(zero_rows)

    # 1) Tagesabsatz je Standorttyp
    fig, ax = plt.subplots(figsize=(11, 5.2))
    for lt in LOCATION_TYPES:
        subset = daily_df[daily_df["location_type"] == lt]
        if subset.empty:
            continue
        ax.plot(subset["date"], subset["total_sales"], linewidth=1.2, label=lt)
    ax.set_title("Tagesabsatz nach Standorttyp")
    ax.set_xlabel("Datum")
    ax.set_ylabel("Summe sales_count pro Tag")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "daily_total_sales_by_location_type.png", dpi=150)
    plt.close(fig)

    # 2) Verteilung Tagesabsatz je Standorttyp
    fig, ax = plt.subplots(figsize=(10, 5.2))
    box_data = []
    labels = []
    for lt in LOCATION_TYPES:
        vals = daily_df.loc[daily_df["location_type"] == lt, "total_sales"].to_numpy()
        if vals.size == 0:
            continue
        box_data.append(vals)
        labels.append(lt)
    ax.boxplot(box_data, labels=labels, showfliers=False)
    ax.set_title("Verteilung der Tagesabsaetze je Standorttyp")
    ax.set_xlabel("Standorttyp")
    ax.set_ylabel("Tagesabsatz")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "daily_sales_distribution_by_location_type.png", dpi=150)
    plt.close(fig)

    # 3) Gesamtabsatz nach Standorttyp x Timeslot (Summe)
    pivot = (
        slot_df.pivot(index="location_type", columns="timeslot", values="total_sales")
        .reindex(index=LOCATION_TYPES, columns=TIMESLOTS)
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.to_numpy(), cmap="YlGn", aspect="auto")
    ax.set_xticks(np.arange(len(TIMESLOTS)))
    ax.set_xticklabels(TIMESLOTS)
    ax.set_yticks(np.arange(len(LOCATION_TYPES)))
    ax.set_yticklabels(LOCATION_TYPES)
    ax.set_title("Gesamtabsatz nach Standorttyp und Timeslot")
    ax.set_xlabel("Timeslot")
    ax.set_ylabel("Standorttyp")
    for i in range(len(LOCATION_TYPES)):
        for j in range(len(TIMESLOTS)):
            ax.text(j, i, f"{pivot.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Summe sales_count")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "total_sales_by_location_type_timeslot.png", dpi=150)
    plt.close(fig)

    # 4) Nullanteil je Standorttyp
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(zero_df["location_type"], zero_df["zero_share"], color="#4c78a8")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Standorttyp")
    ax.set_ylabel("Zero Share")
    ax.set_title("Anteil Nullzeilen je Standorttyp")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "zero_share_by_location_type.png", dpi=150)
    plt.close(fig)

    return {
        "daily_totals_by_location_type": daily_df,
        "total_sales_by_location_type_timeslot": slot_df,
        "zero_share_by_location_type": zero_df,
    }


def plot_pred_vs_true_binned(binned_df: pd.DataFrame, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for model_name, grp in binned_df.groupby("model", observed=True):
        ax.plot(grp["mean_pred"], grp["mean_true"], marker="o", label=model_name)

    max_v = max(float(binned_df["mean_pred"].max()), float(binned_df["mean_true"].max()))
    ax.plot([0, max_v], [0, max_v], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("Gebinnte mittlere Vorhersage")
    ax.set_ylabel("Gebinnter mittlerer Ist-Absatz")
    ax.set_title("Pred vs True (gebinnt)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_reco_metrics(reco_metrics_df: pd.DataFrame, output_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))

    axes[0].bar(reco_metrics_df["model"], reco_metrics_df["precision_at_10"], color="#9467bd")
    axes[0].set_title("Precision@10")
    axes[0].set_ylim(0, max(0.01, float(reco_metrics_df["precision_at_10"].max()) * 1.15))
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(reco_metrics_df["model"], reco_metrics_df["ndcg_at_10"], color="#8c564b")
    axes[1].set_title("NDCG@10")
    axes[1].set_ylim(0, max(0.01, float(reco_metrics_df["ndcg_at_10"].max()) * 1.15))
    axes[1].tick_params(axis="x", rotation=20)

    fig.suptitle("Top-K-Empfehlungsmetriken im Test")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_cluster_profiles(cluster_profiles_df: pd.DataFrame, output_path: str) -> None:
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
    data = cluster_profiles_df.set_index("cluster")[feature_cols]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    im = ax.imshow(data.to_numpy(), cmap="YlGnBu", aspect="auto")
    ax.set_xticks(np.arange(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(data.index)))
    ax.set_yticklabels([f"Cluster {c}" for c in data.index])
    ax.set_title("Clusterprofile (Mittelwerte)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Wert")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_summary_tables(rows: list[dict], output_path: str) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
