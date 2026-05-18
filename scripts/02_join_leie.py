"""
02_join_leie.py
---------------
Week 1, Step 2 — Join LEIE excluded providers to CMS data on NPI.
Creates binary fraud_label column. Reports class imbalance.
Saves provider-level aggregate as Parquet for EDA and modeling.

Usage:
    python scripts/02_join_leie.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_spark, load_cms_data, load_leie_data
from src.fraud_labeler import (
    join_leie, check_class_balance, aggregate_by_provider, get_fraud_providers
)

# ── Paths ───────────────────────────────────────────────────────────────────
CMS_PATH        = os.path.join("data", "raw",       "medicare_part_d_2022.csv")
LEIE_PATH       = os.path.join("data", "raw",       "UPDATED.csv")
LABELED_OUT     = os.path.join("data", "processed", "cms_labeled.parquet")
PROVIDER_OUT    = os.path.join("data", "processed", "providers_aggregated.parquet")


def main():
    print("=" * 60)
    print("  Healthcare Fraud Detection — Week 1: LEIE Join & Labeling")
    print("=" * 60)

    spark = get_spark()

    # ── Load both datasets ──────────────────────────────────────────────────
    for path in [CMS_PATH, LEIE_PATH]:
        if not os.path.exists(path):
            print(f"\n❌ Missing: {path}")
            print("Run 01_load_data.py first and ensure data is downloaded.")
            sys.exit(1)

    cms_df  = load_cms_data(spark, CMS_PATH)
    leie_df = load_leie_data(spark, LEIE_PATH)

    # ── Join + label ────────────────────────────────────────────────────────
    print("\n── Joining on NPI... ────────────────────────────────")
    labeled_df = join_leie(cms_df, leie_df)

    # ── Class balance report ─────────────────────────────────────────────────
    dist = check_class_balance(labeled_df)

    # ── Sample fraud providers ──────────────────────────────────────────────
    print("\n── Sample Excluded Providers Found in CMS Data ──────")
    fraud_providers = get_fraud_providers(labeled_df)
    fraud_count = fraud_providers.count()
    print(f"  Total excluded NPIs present in CMS dataset: {fraud_count:,}")
    fraud_providers.show(10, truncate=True)

    # ── Provider-level aggregation ──────────────────────────────────────────
    print("\n── Aggregating to provider level... ────────────────")
    provider_df = aggregate_by_provider(labeled_df)
    provider_count = provider_df.count()
    print(f"  Provider-level rows: {provider_count:,}")

    # ── Save outputs ────────────────────────────────────────────────────────
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)

    print(f"\n── Saving labeled data → {LABELED_OUT}")
    labeled_df.write.mode("overwrite").parquet(LABELED_OUT)

    print(f"── Saving provider aggregates → {PROVIDER_OUT}")
    provider_df.write.mode("overwrite").parquet(PROVIDER_OUT)

    print("\n✓ Labeling complete. Run: python scripts/03_run_eda.py")
    spark.stop()


if __name__ == "__main__":
    main()