"""
data_loader.py
--------------
Loads the CMS Medicare Part D Prescriber dataset using PySpark.
Handles schema enforcement, null detection, and basic profiling.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType
)
import os

# ── Key columns we care about for fraud detection ──────────────────────────
KEY_COLUMNS = [
    "NPI",
    "nppes_provider_last_org_name",
    "nppes_provider_first_name",
    "nppes_provider_city",
    "nppes_provider_state",
    "specialty_description",
    "drug_name",
    "total_claim_count",
    "total_30_day_fill_count",
    "total_day_supply",
    "total_drug_cost",
    "bene_count",
    "ge65_suppress_flag",
]

# ── Explicit schema for faster loading (avoids full CSV scan) ───────────────
CMS_SCHEMA = StructType([
    StructField("NPI",                          StringType(),  True),
    StructField("nppes_provider_last_org_name", StringType(),  True),
    StructField("nppes_provider_first_name",    StringType(),  True),
    StructField("nppes_provider_city",          StringType(),  True),
    StructField("nppes_provider_state",         StringType(),  True),
    StructField("nppes_provider_zip5",          StringType(),  True),
    StructField("nppes_provider_country",       StringType(),  True),
    StructField("nppes_credentials",            StringType(),  True),
    StructField("nppes_provider_gender",        StringType(),  True),
    StructField("nppes_entity_code",            StringType(),  True),
    StructField("nppes_provider_street1",       StringType(),  True),
    StructField("specialty_description",        StringType(),  True),
    StructField("description_flag",             StringType(),  True),
    StructField("drug_name",                    StringType(),  True),
    StructField("generic_name",                 StringType(),  True),
    StructField("total_claim_count",            DoubleType(),  True),
    StructField("total_30_day_fill_count",      DoubleType(),  True),
    StructField("total_day_supply",             DoubleType(),  True),
    StructField("total_drug_cost",              DoubleType(),  True),
    StructField("bene_count",                   DoubleType(),  True),
    StructField("ge65_suppress_flag",           StringType(),  True),
    StructField("total_claim_count_ge65",       DoubleType(),  True),
    StructField("total_30_day_fill_count_ge65", DoubleType(),  True),
    StructField("total_day_supply_ge65",        DoubleType(),  True),
    StructField("total_drug_cost_ge65",         DoubleType(),  True),
    StructField("bene_count_ge65",              DoubleType(),  True),
])


def get_spark(app_name: str = "healthcare-fraud-detection") -> SparkSession:
    """
    Create or retrieve a local SparkSession.
    Uses local[*] — all available CPU cores.
    """
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")   # small for local dev
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def load_cms_data(spark: SparkSession, path: str, use_schema: bool = True):
    """
    Load the CMS Medicare Part D CSV into a Spark DataFrame.

    Parameters
    ----------
    spark       : active SparkSession
    path        : path to medicare_part_d_2022.csv
    use_schema  : if True, apply CMS_SCHEMA for faster load

    Returns
    -------
    Spark DataFrame
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CMS data not found at: {path}\n"
            "Download from: https://data.cms.gov\n"
            "Search: 'Medicare Part D Prescribers by Provider and Drug 2022'"
        )

    print(f"[data_loader] Loading CMS data from: {path}")

    reader = spark.read.option("header", "true").option("inferSchema", not use_schema)

    if use_schema:
        reader = reader.schema(CMS_SCHEMA)

    df = reader.csv(path)
    print(f"[data_loader] Loaded {df.count():,} rows | {len(df.columns)} columns")
    return df


def load_leie_data(spark: SparkSession, path: str):
    """
    Load the OIG LEIE exclusions list.

    Parameters
    ----------
    spark : active SparkSession
    path  : path to UPDATED.csv

    Returns
    -------
    Spark DataFrame with NPI column normalized
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"LEIE data not found at: {path}\n"
            "Download from: https://oig.hhs.gov/exclusions/exclusions_list.asp"
        )

    print(f"[data_loader] Loading LEIE exclusions from: {path}")
    df = (
        spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .csv(path)
    )

    # Normalize column names to uppercase for consistent joining
    df = df.toDF(*[c.upper() for c in df.columns])

    # NPI may appear as "NPI" or "NATIONAL PROVIDER IDENTIFIER"
    if "NPI" not in df.columns and "NATIONAL PROVIDER IDENTIFIER" in df.columns:
        df = df.withColumnRenamed("NATIONAL PROVIDER IDENTIFIER", "NPI")

    print(f"[data_loader] Loaded {df.count():,} excluded entities")
    return df


def check_nulls(df, columns: list = None):
    """
    Count null values in each column.

    Returns a Pandas DataFrame summarizing null counts + percentages.
    """
    cols = columns or df.columns
    total = df.count()

    null_counts = df.select([
        F.count(F.when(F.col(c).isNull() | (F.col(c) == ""), c)).alias(c)
        for c in cols
    ]).toPandas().T

    null_counts.columns = ["null_count"]
    null_counts["null_pct"] = (null_counts["null_count"] / total * 100).round(2)
    null_counts = null_counts.sort_values("null_count", ascending=False)

    return null_counts


def profile_dataframe(df):
    """
    Print schema + summary statistics for key numeric columns.
    """
    print("\n── Schema ──────────────────────────────────────────")
    df.printSchema()

    print("\n── Summary Statistics (numeric columns) ────────────")
    numeric_cols = [
        f.name for f in df.schema.fields
        if isinstance(f.dataType, (DoubleType, IntegerType))
    ]
    if numeric_cols:
        df.select(numeric_cols).describe().show(truncate=False)

    print("\n── Null Counts ─────────────────────────────────────")
    nulls = check_nulls(df, KEY_COLUMNS)
    print(nulls.to_string())
    return nulls