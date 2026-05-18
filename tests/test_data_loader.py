"""
test_data_loader.py
-------------------
Basic unit tests for data loading and fraud labeling logic.
Uses small synthetic data so no actual CMS files are needed.

Run with:
    python -m pytest tests/ -v
"""

import pytest
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fraud_labeler import join_leie, check_class_balance, aggregate_by_provider
from src.data_loader import check_nulls


@pytest.fixture(scope="session")
def spark():
    """Shared SparkSession for all tests."""
    session = (
        SparkSession.builder
        .appName("test-fraud-detection")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture
def sample_cms(spark):
    """Minimal CMS-like DataFrame."""
    data = [
        ("1234567890", "Smith",  "John",  "NY", "Internal Medicine", "Lisinopril", 150.0, 4500.0, 12000.0, 120.0),
        ("2345678901", "Jones",  "Mary",  "CA", "Family Practice",   "Metformin",  200.0, 6000.0,  8500.0, 180.0),
        ("3456789012", "Brown",  "James", "TX", "Cardiology",        "Atorvastatin", 80.0, 2400.0, 15000.0, 70.0),
        ("9999999999", "Fraudster", "Bad", "FL", "Pain Management",  "Oxycodone",  500.0, 15000.0, 45000.0, 400.0),
        ("8888888888", "Also",   "Bad",   "FL", "Pain Management",  "Hydrocodone", 600.0, 18000.0, 50000.0, 490.0),
    ]
    schema = StructType([
        StructField("NPI",                          StringType(), True),
        StructField("nppes_provider_last_org_name", StringType(), True),
        StructField("nppes_provider_first_name",    StringType(), True),
        StructField("nppes_provider_state",         StringType(), True),
        StructField("specialty_description",        StringType(), True),
        StructField("drug_name",                    StringType(), True),
        StructField("total_claim_count",            DoubleType(), True),
        StructField("total_day_supply",             DoubleType(), True),
        StructField("total_drug_cost",              DoubleType(), True),
        StructField("bene_count",                   DoubleType(), True),
    ])
    return spark.createDataFrame(data, schema)


@pytest.fixture
def sample_leie(spark):
    """Minimal LEIE-like DataFrame — excludes 2 of the 5 providers."""
    data = [("9999999999",), ("8888888888",)]
    schema = StructType([StructField("NPI", StringType(), True)])
    return spark.createDataFrame(data, schema)


# ── Tests ───────────────────────────────────────────────────────────────────

class TestJoinLEIE:
    def test_fraud_label_created(self, sample_cms, sample_leie):
        result = join_leie(sample_cms, sample_leie)
        assert "fraud_label" in result.columns

    def test_fraud_count_correct(self, sample_cms, sample_leie):
        result = join_leie(sample_cms, sample_leie)
        fraud_count = result.filter(F.col("fraud_label") == 1).count()
        assert fraud_count == 2, f"Expected 2 fraud rows, got {fraud_count}"

    def test_legit_count_correct(self, sample_cms, sample_leie):
        result = join_leie(sample_cms, sample_leie)
        legit_count = result.filter(F.col("fraud_label") == 0).count()
        assert legit_count == 3, f"Expected 3 legit rows, got {legit_count}"

    def test_no_rows_dropped(self, sample_cms, sample_leie):
        result = join_leie(sample_cms, sample_leie)
        assert result.count() == sample_cms.count()

    def test_fraud_label_binary(self, sample_cms, sample_leie):
        result = join_leie(sample_cms, sample_leie)
        labels = {row["fraud_label"] for row in result.select("fraud_label").collect()}
        assert labels <= {0, 1}, f"Non-binary labels found: {labels}"


class TestCheckNulls:
    def test_no_nulls_in_clean_data(self, sample_cms):
        result = check_nulls(sample_cms, ["NPI", "drug_name"])
        assert result["null_count"].sum() == 0

    def test_detects_nulls(self, spark):
        data = [("123", None), ("456", "Aspirin")]
        schema = StructType([
            StructField("NPI", StringType(), True),
            StructField("drug_name", StringType(), True),
        ])
        df = spark.createDataFrame(data, schema)
        result = check_nulls(df, ["NPI", "drug_name"])
        assert result.loc["drug_name", "null_count"] == 1


class TestAggregateByProvider:
    def test_provider_rows_less_than_drug_rows(self, sample_cms, sample_leie):
        labeled = join_leie(sample_cms, sample_leie)
        aggregated = aggregate_by_provider(labeled)
        # Each NPI has 1 drug row in sample, so count should be equal here
        # In real data: provider rows << drug-level rows
        assert aggregated.count() <= labeled.count()

    def test_aggregated_has_fraud_label(self, sample_cms, sample_leie):
        labeled = join_leie(sample_cms, sample_leie)
        aggregated = aggregate_by_provider(labeled)
        assert "fraud_label" in aggregated.columns

    def test_total_claims_positive(self, sample_cms, sample_leie):
        labeled = join_leie(sample_cms, sample_leie)
        aggregated = aggregate_by_provider(labeled)
        min_claims = aggregated.agg(F.min("total_claims")).collect()[0][0]
        assert min_claims > 0