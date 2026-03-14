"""
Test suite for StayWise ETL Pipeline.
Tests schema creation, bronze ingestion, silver cleaning, gold scoring, and feature engineering.
"""
import pytest
import sqlite3
import pandas as pd


# ── Helpers ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def real_db_tables():
    """Returns list of tables from the real warehouse for schema tests."""
    from src.warehouse.sqlite_client import list_tables
    return list_tables()


# ── Test 1: Schema ───────────────────────────────────────────────────────────

EXPECTED_TABLES = [
    'bronze_raw_customers',
    'bronze_stream_events',
    'silver_customers',
    'gold_dim_payment',
    'gold_dim_device',
    'gold_dim_city',
    'gold_fact_customers',
    'gold_ml_predictions',
]

def test_all_schemas_exist(real_db_tables):
    """All 8 required tables must exist after create_all_schemas()."""
    for table in EXPECTED_TABLES:
        assert table in real_db_tables, f"Missing table: {table}"


# ── Test 2: Bronze ───────────────────────────────────────────────────────────

def test_bronze_row_count():
    """bronze_raw_customers must have >= 5630 rows after ingestion."""
    from src.warehouse.sqlite_client import query
    result = query('SELECT COUNT(*) as cnt FROM bronze_raw_customers')
    cnt = result['cnt'].iloc[0]
    assert cnt >= 5630, f"Expected >= 5630 rows, got {cnt}"


# ── Test 3: Silver ───────────────────────────────────────────────────────────

def test_silver_no_nulls_in_critical_columns():
    """After cleaning, Tenure and SatisfactionScore should have zero nulls."""
    from src.warehouse.sqlite_client import query
    df = query('SELECT Tenure, SatisfactionScore FROM silver_customers')
    assert df['Tenure'].isnull().sum() == 0,           "Nulls found in Tenure after cleaning!"
    assert df['SatisfactionScore'].isnull().sum() == 0, "Nulls found in SatisfactionScore after cleaning!"


# ── Test 4: Gold Scoring Column ──────────────────────────────────────────────

def test_gold_fact_has_expected_columns():
    """gold_fact_customers must contain customer_sk, CustomerID, Churn, EngagementScore."""
    from src.warehouse.sqlite_client import query
    df = query('SELECT * FROM gold_fact_customers LIMIT 1')
    required = ['customer_sk', 'CustomerID', 'Churn', 'EngagementScore']
    for col in required:
        assert col in df.columns, f"Missing column in gold_fact_customers: {col}"


# ── Test 5: TenureGroup values ───────────────────────────────────────────────

def test_tenure_group_values():
    """TenureGroup column must only contain the 5 defined bucket labels."""
    from src.warehouse.sqlite_client import query
    df = query('SELECT DISTINCT TenureGroup FROM silver_customers')
    valid_groups = {'0-3m', '3-6m', '6-12m', '1-2yr', '2yr+'}
    actual_groups = set(df['TenureGroup'].dropna().tolist())
    unexpected = actual_groups - valid_groups
    assert not unexpected, f"Unexpected TenureGroup values: {unexpected}"


# ── Test: DQ Rules ───────────────────────────────────────────────────────────

def test_dq_rules_pass_on_clean_data():
    """run_dq_rules should pass on a well-formed DataFrame."""
    from src.pipeline.profile import run_dq_rules
    df = pd.DataFrame({
        'CustomerID': [1, 2, 3],
        'Churn': [0, 1, 0],
        'Tenure': [5.0, 12.0, 30.0],
        'SatisfactionScore': [3, 4, 5],
    })
    result = run_dq_rules(df)
    assert result['passed'] is True
    assert result['failures'] == {}

def test_dq_rules_fail_on_nulls():
    """run_dq_rules should detect nulls in critical columns."""
    from src.pipeline.profile import run_dq_rules
    df = pd.DataFrame({
        'CustomerID': [1, 2, 3],
        'Churn': [0, None, 0],   # null here
        'Tenure': [5.0, 12.0, 30.0],
        'SatisfactionScore': [3, 4, 5],
    })
    result = run_dq_rules(df)
    assert result['passed'] is False
    assert 'Churn' in result['failures']
