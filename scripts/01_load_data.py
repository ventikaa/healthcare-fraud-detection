"""
01_load_data.py
---------------
Week 1, Step 1 — Load CMS Medicare Part D data using PySpark.
Validates schema, reports null counts, prints basic stats.

Usage:
    python scripts/01_load_data.py
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_spark, load_cms_data, load_leie_data, profile_dataframe

# ── Paths ───────────────────────────────────────────────────────────────────
CMS_PATH  = os.path.join("data", "raw", "medicare_part_d_2022.csv")
LEIE_PATH = os.path.join("data", "raw", "UPDATED.csv")


def main():
    print("=" * 60)
    print("  Healthcare Fraud Detection — Week 1: Data Loading")
    print("=" * 60)

    spark = get_spark()

    # ── Load CMS data ───────────────────────────────────────────────────────
    try:
        cms_df = load_cms_data(spark, CMS_PATH)
    except FileNotFoundError as e:
        print(f"\n❌ {e}")
        print("\nTo continue: download the CMS dataset and place it at:")
        print(f"  {os.path.abspath(CMS_PATH)}")
        sys.exit(1)

    # ── Profile ─────────────────────────────────────────────────────────────
    profile_dataframe(cms_df)

    # ── Quick sanity checks ─────────────────────────────────────────────────
    print("\n── Sample Rows ─────────────────────────────────────")
    cms_df.select(
        "NPI", "specialty_description", "drug_name",
        "total_claim_count", "total_drug_cost"
    ).show(10, truncate=True)

    print("\n── Distinct Providers ──────────────────────────────")
    n_providers = cms_df.select("NPI").distinct().count()
    print(f"  Unique NPIs: {n_providers:,}")

    print("\n── Distinct Drugs ──────────────────────────────────")
    n_drugs = cms_df.select("drug_name").distinct().count()
    print(f"  Unique drugs: {n_drugs:,}")

    print("\n── Distinct Specialties ────────────────────────────")
    n_specs = cms_df.select("specialty_description").distinct().count()
    print(f"  Unique specialties: {n_specs:,}")

    # ── Load LEIE ───────────────────────────────────────────────────────────
    print("\n── LEIE Exclusions ──────────────────────────────────")
    try:
        leie_df = load_leie_data(spark, LEIE_PATH)
        leie_df.show(5, truncate=True)
    except FileNotFoundError as e:
        print(f"\n⚠  {e}")
        print("Download LEIE from: https://oig.hhs.gov/exclusions/exclusions_list.asp")

    print("\n✓ Data loading complete. Run: python scripts/02_join_leie.py")
    spark.stop()


if __name__ == "__main__":
    main()