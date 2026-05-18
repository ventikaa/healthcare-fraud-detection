"""
03_run_eda.py
-------------
Week 1, Step 3 — Generate all 5 EDA visualizations.
Reads from processed Parquet files written by 02_join_leie.py.

Usage:
    python scripts/03_run_eda.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_spark
from src.eda import run_all_visualizations

# ── Paths ───────────────────────────────────────────────────────────────────
LABELED_PATH   = os.path.join("data", "processed", "cms_labeled.parquet")
PROVIDER_PATH  = os.path.join("data", "processed", "providers_aggregated.parquet")


def main():
    print("=" * 60)
    print("  Healthcare Fraud Detection — Week 1: EDA")
    print("=" * 60)

    for path in [LABELED_PATH, PROVIDER_PATH]:
        if not os.path.exists(path):
            print(f"\n❌ Missing: {path}")
            print("Run 02_join_leie.py first to generate processed data.")
            sys.exit(1)

    spark = get_spark()

    print("\n── Loading processed data... ───────────────────────")
    labeled_df  = spark.read.parquet(LABELED_PATH)
    provider_df = spark.read.parquet(PROVIDER_PATH)

    print(f"  Labeled rows:   {labeled_df.count():,}")
    print(f"  Provider rows:  {provider_df.count():,}")

    # Convert provider-level to Pandas for matplotlib (much smaller)
    print("\n── Converting provider data to Pandas for plotting...")
    provider_pdf = provider_df.toPandas()

    # ── Generate all 5 visualizations ──────────────────────────────────────
    print("\n── Generating visualizations... ────────────────────")
    paths = run_all_visualizations(labeled_df, provider_pdf)

    print("\n── Visualization Summary ────────────────────────────")
    for i, p in enumerate(paths, 1):
        print(f"  Plot {i}: {p}")

    print("\n✓ EDA complete!")
    print("  Open outputs/figures/ to review all 5 plots.")
    print("  Next: open notebooks/week1_eda.ipynb for interactive analysis.")
    spark.stop()


if __name__ == "__main__":
    main()