"""
fraud_labeler.py
----------------
Joins CMS Medicare data with the OIG LEIE exclusions list on NPI.
Creates a binary fraud_label column: 1 = excluded provider, 0 = not.
"""

from pyspark.sql import functions as F
from pyspark.sql import DataFrame


def join_leie(cms_df: DataFrame, leie_df: DataFrame) -> DataFrame:
    """
    Left-join CMS prescriber data with LEIE exclusions on NPI.

    Logic:
    - NPI must be non-null and non-empty in both datasets
    - After join, any matched NPI gets fraud_label = 1
    - Unmatched rows get fraud_label = 0

    Parameters
    ----------
    cms_df  : CMS Medicare Part D Spark DataFrame
    leie_df : OIG LEIE exclusions Spark DataFrame

    Returns
    -------
    Spark DataFrame with added `fraud_label` column (IntegerType)
    """

    # ── Prepare LEIE: keep only NPI, add a flag column ─────────────────────
    leie_npis = (
        leie_df
        .filter(F.col("NPI").isNotNull() & (F.col("NPI") != ""))
        .select(F.col("NPI").alias("leie_npi"))
        .distinct()
    )

    # ── Prepare CMS: ensure NPI is clean ───────────────────────────────────
    cms_clean = cms_df.filter(
        F.col("NPI").isNotNull() & (F.col("NPI") != "")
    )

    # ── Left join on NPI ────────────────────────────────────────────────────
    joined = cms_clean.join(
        leie_npis,
        cms_clean["NPI"] == leie_npis["leie_npi"],
        how="left"
    )

    # ── Create binary label ─────────────────────────────────────────────────
    labeled = joined.withColumn(
        "fraud_label",
        F.when(F.col("leie_npi").isNotNull(), 1).otherwise(0)
    ).drop("leie_npi")

    return labeled


def check_class_balance(labeled_df: DataFrame):
    """
    Print and return fraud label distribution.

    Expected: fraud < 1% of total records.

    Returns
    -------
    Pandas DataFrame with label counts and percentages
    """
    total = labeled_df.count()

    distribution = (
        labeled_df
        .groupBy("fraud_label")
        .agg(F.count("*").alias("count"))
        .withColumn("percentage", F.round(F.col("count") / total * 100, 4))
        .orderBy("fraud_label")
        .toPandas()
    )

    print("\n── Class Balance ────────────────────────────────────")
    print(distribution.to_string(index=False))
    print(f"\nTotal records: {total:,}")

    fraud_pct = distribution[distribution["fraud_label"] == 1]["percentage"].values
    if len(fraud_pct) > 0:
        pct = fraud_pct[0]
        print(f"\nFraud rate: {pct:.4f}%")
        if pct < 1.0:
            print("⚠  Heavy class imbalance detected — use class_weight or SMOTE in modeling")
        else:
            print("✓  Class balance looks reasonable")
    else:
        print("⚠  No fraud labels found — verify LEIE join on NPI column")

    return distribution


def get_fraud_providers(labeled_df: DataFrame) -> DataFrame:
    """
    Return only the distinct NPIs labeled as fraud.
    Useful for downstream analysis and cross-referencing.
    """
    return (
        labeled_df
        .filter(F.col("fraud_label") == 1)
        .select("NPI", "nppes_provider_last_org_name",
                "nppes_provider_first_name", "specialty_description",
                "nppes_provider_state")
        .distinct()
    )


def aggregate_by_provider(labeled_df: DataFrame) -> DataFrame:
    """
    Collapse drug-level rows to provider-level aggregates.
    Each NPI gets one row with summed/averaged claim metrics.
    This is the base table for feature engineering in Week 2.
    """
    return (
        labeled_df
        .groupBy(
            "NPI",
            "nppes_provider_last_org_name",
            "nppes_provider_first_name",
            "nppes_provider_city",
            "nppes_provider_state",
            "specialty_description",
            "fraud_label"
        )
        .agg(
            F.count("drug_name").alias("unique_drugs_prescribed"),
            F.sum("total_claim_count").alias("total_claims"),
            F.sum("total_day_supply").alias("total_day_supply"),
            F.sum("total_drug_cost").alias("total_drug_cost"),
            F.sum("bene_count").alias("total_beneficiaries"),
            F.avg("total_drug_cost").alias("avg_cost_per_drug"),
            F.avg("total_claim_count").alias("avg_claims_per_drug"),
            F.max("total_drug_cost").alias("max_single_drug_cost"),
        )
        .withColumn(
            "cost_per_claim",
            F.round(F.col("total_drug_cost") / F.col("total_claims"), 2)
        )
    )