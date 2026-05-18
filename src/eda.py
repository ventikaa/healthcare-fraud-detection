"""
eda.py
------
EDA helper functions — generates the 5 required Week 1 visualizations.
All functions accept either Spark DataFrames (converted internally) or
Pandas DataFrames for flexibility.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pyspark.sql import functions as F

# ── Output directory ────────────────────────────────────────────────────────
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ── Plot style ──────────────────────────────────────────────────────────────
PALETTE = {
    "primary":    "#0A2342",
    "accent":     "#E63946",
    "neutral":    "#457B9D",
    "light":      "#A8DADC",
    "background": "#F8F9FA",
    "fraud":      "#E63946",
    "legit":      "#2A9D8F",
}

plt.rcParams.update({
    "figure.facecolor":  PALETTE["background"],
    "axes.facecolor":    PALETTE["background"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
})


def _save(fig, filename: str):
    path = os.path.join(FIGURES_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[eda] Saved → {path}")
    return path


# ── Plot 1: Claim Count Distribution ───────────────────────────────────────

def plot_claim_distribution(df_spark, sample_fraction: float = 0.01):
    """
    Plot 1: Distribution of total_claim_count per provider-drug row.
    Uses log scale due to heavy right skew in claims data.
    """
    print("[eda] Generating Plot 1: Claim count distribution...")

    # Sample for plotting (full dataset too large for matplotlib)
    pdf = (
        df_spark
        .select("total_claim_count")
        .filter(F.col("total_claim_count").isNotNull())
        .sample(fraction=sample_fraction)
        .toPandas()
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Total Claim Count Distribution", fontsize=16, fontweight="bold",
                 color=PALETTE["primary"])

    # Raw distribution
    axes[0].hist(pdf["total_claim_count"], bins=100, color=PALETTE["neutral"],
                 edgecolor="white", linewidth=0.3)
    axes[0].set_title("Raw Distribution")
    axes[0].set_xlabel("Total Claims")
    axes[0].set_ylabel("Frequency")
    axes[0].xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x:,.0f}"))

    # Log-transformed
    log_vals = np.log1p(pdf["total_claim_count"])
    axes[1].hist(log_vals, bins=80, color=PALETTE["primary"],
                 edgecolor="white", linewidth=0.3)
    axes[1].set_title("Log-Transformed (log1p)")
    axes[1].set_xlabel("log(1 + Total Claims)")
    axes[1].set_ylabel("Frequency")

    fig.tight_layout()
    return _save(fig, "01_claim_count_distribution.png")


# ── Plot 2: Top Specialties ─────────────────────────────────────────────────

def plot_top_specialties(df_spark, top_n: int = 20):
    """
    Plot 2: Top N prescriber specialties by total claim volume.
    """
    print("[eda] Generating Plot 2: Top specialties...")

    pdf = (
        df_spark
        .groupBy("specialty_description")
        .agg(F.sum("total_claim_count").alias("total_claims"))
        .orderBy(F.desc("total_claims"))
        .limit(top_n)
        .toPandas()
        .sort_values("total_claims")
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(pdf["specialty_description"], pdf["total_claims"],
                   color=PALETTE["neutral"], edgecolor="white")

    # Highlight top bar
    bars[-1].set_color(PALETTE["accent"])

    ax.set_title(f"Top {top_n} Specialties by Total Claim Volume",
                 color=PALETTE["primary"])
    ax.set_xlabel("Total Claims")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))

    fig.tight_layout()
    return _save(fig, "02_top_specialties.png")


# ── Plot 3: Cost Per Claim by Specialty ────────────────────────────────────

def plot_cost_per_claim_by_specialty(df_spark, top_n: int = 15):
    """
    Plot 3: Median cost-per-claim across top specialties.
    High cost outliers can signal fraud patterns.
    """
    print("[eda] Generating Plot 3: Cost per claim by specialty...")

    # Compute cost per claim row-level first
    df_with_cost = df_spark.withColumn(
        "cost_per_claim",
        F.col("total_drug_cost") / F.col("total_claim_count")
    ).filter(
        F.col("cost_per_claim").isNotNull() &
        (F.col("cost_per_claim") > 0) &
        (F.col("cost_per_claim") < 100_000)   # remove extreme outliers for viz
    )

    # Get top N specialties by volume first so we compare apples-to-apples
    top_specs = (
        df_spark
        .groupBy("specialty_description")
        .agg(F.count("*").alias("cnt"))
        .orderBy(F.desc("cnt"))
        .limit(top_n)
        .select("specialty_description")
        .toPandas()["specialty_description"]
        .tolist()
    )

    pdf = (
        df_with_cost
        .filter(F.col("specialty_description").isin(top_specs))
        .groupBy("specialty_description")
        .agg(
            F.percentile_approx("cost_per_claim", 0.5).alias("median_cost_per_claim"),
            F.avg("cost_per_claim").alias("mean_cost_per_claim"),
        )
        .orderBy(F.desc("median_cost_per_claim"))
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    colors = [PALETTE["accent"] if i < 3 else PALETTE["light"]
              for i in range(len(pdf))]

    bars = ax.barh(pdf["specialty_description"], pdf["median_cost_per_claim"],
                   color=colors, edgecolor="white")

    ax.set_title("Median Cost Per Claim by Specialty\n(top specialties by volume)",
                 color=PALETTE["primary"])
    ax.set_xlabel("Median Cost Per Claim ($)")
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Annotate highest-cost specialties
    for i, (val, spec) in enumerate(zip(pdf["median_cost_per_claim"],
                                         pdf["specialty_description"])):
        if i < 3:
            ax.text(val + 5, i, f"${val:,.0f}", va="center", fontsize=9,
                    color=PALETTE["accent"], fontweight="bold")

    fig.tight_layout()
    return _save(fig, "03_cost_per_claim_by_specialty.png")


# ── Plot 4: Fraud vs Non-Fraud Claim Patterns ──────────────────────────────

def plot_fraud_vs_legit(provider_df_pandas: pd.DataFrame):
    """
    Plot 4: Side-by-side comparison of fraud vs legitimate prescriber metrics.
    Requires provider-level aggregated Pandas DataFrame with `fraud_label` column.
    """
    print("[eda] Generating Plot 4: Fraud vs non-fraud patterns...")

    metrics = {
        "total_claims":       "Total Claims",
        "unique_drugs_prescribed": "Unique Drugs Prescribed",
        "avg_cost_per_drug":  "Avg Cost Per Drug ($)",
        "total_day_supply":   "Total Day Supply",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Fraud vs. Legitimate Provider — Claim Pattern Comparison",
                 fontsize=15, fontweight="bold", color=PALETTE["primary"])

    for ax, (col, label) in zip(axes.flatten(), metrics.items()):
        if col not in provider_df_pandas.columns:
            ax.set_visible(False)
            continue

        fraud_vals = provider_df_pandas[provider_df_pandas["fraud_label"] == 1][col].dropna()
        legit_vals = provider_df_pandas[provider_df_pandas["fraud_label"] == 0][col].dropna()

        # Cap at 99th percentile for legibility
        cap = legit_vals.quantile(0.99)
        fraud_clipped = fraud_vals.clip(upper=cap)
        legit_clipped = legit_vals.clip(upper=cap)

        ax.hist(legit_clipped, bins=60, alpha=0.6, color=PALETTE["legit"],
                label="Legitimate", density=True)
        ax.hist(fraud_clipped, bins=60, alpha=0.8, color=PALETTE["fraud"],
                label="Fraud", density=True)

        ax.set_title(label, color=PALETTE["primary"])
        ax.set_ylabel("Density")
        ax.legend(fontsize=9)

    fig.tight_layout()
    return _save(fig, "04_fraud_vs_legit_patterns.png")


# ── Plot 5: Geographic Distribution ────────────────────────────────────────

def plot_geographic_distribution(df_spark):
    """
    Plot 5: Claim volume and fraud rate by US state.
    """
    print("[eda] Generating Plot 5: Geographic distribution...")

    pdf = (
        df_spark
        .filter(F.col("nppes_provider_state").isNotNull())
        .groupBy("nppes_provider_state")
        .agg(
            F.sum("total_claim_count").alias("total_claims"),
            F.avg("fraud_label").alias("fraud_rate"),
            F.count("*").alias("record_count"),
        )
        .orderBy(F.desc("total_claims"))
        .limit(40)
        .toPandas()
        .sort_values("total_claims", ascending=False)
    )

    fig, axes = plt.subplots(2, 1, figsize=(16, 12))
    fig.suptitle("Geographic Distribution — Claims & Fraud by State",
                 fontsize=15, fontweight="bold", color=PALETTE["primary"])

    # Top: total claims by state
    colors_claims = [PALETTE["accent"] if i < 5 else PALETTE["neutral"]
                     for i in range(len(pdf))]
    axes[0].bar(pdf["nppes_provider_state"], pdf["total_claims"],
                color=colors_claims, edgecolor="white")
    axes[0].set_title("Total Claims by State")
    axes[0].set_ylabel("Total Claims")
    axes[0].yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M"))
    axes[0].tick_params(axis="x", rotation=45)

    # Bottom: fraud rate by state
    fraud_pdf = pdf.sort_values("fraud_rate", ascending=False).head(40)
    axes[1].bar(fraud_pdf["nppes_provider_state"], fraud_pdf["fraud_rate"] * 100,
                color=PALETTE["accent"], edgecolor="white")
    axes[1].set_title("Fraud Rate by State (% of Records Labeled Fraud)")
    axes[1].set_ylabel("Fraud Rate (%)")
    axes[1].tick_params(axis="x", rotation=45)

    fig.tight_layout()
    return _save(fig, "05_geographic_distribution.png")


# ── Run all 5 plots ─────────────────────────────────────────────────────────

def run_all_visualizations(cms_labeled_df, provider_pdf=None):
    """
    Convenience function — run all 5 EDA plots in sequence.

    Parameters
    ----------
    cms_labeled_df : Spark DataFrame with fraud_label column (from fraud_labeler)
    provider_pdf   : (optional) Pandas DataFrame aggregated at provider level
                     — if None, plots 4 is skipped
    """
    paths = []
    paths.append(plot_claim_distribution(cms_labeled_df))
    paths.append(plot_top_specialties(cms_labeled_df))
    paths.append(plot_cost_per_claim_by_specialty(cms_labeled_df))

    if provider_pdf is not None:
        paths.append(plot_fraud_vs_legit(provider_pdf))
    else:
        print("[eda] Skipping Plot 4 — pass provider_pdf to enable fraud comparison")

    paths.append(plot_geographic_distribution(cms_labeled_df))

    print(f"\n[eda] ✓ All visualizations saved to: {FIGURES_DIR}")
    return paths