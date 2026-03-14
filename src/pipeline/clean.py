"""
Cleaning module for StayWise ETL Pipeline.
Executes sequence of cleaning routines to prepare bronze data for silver layer.
"""
import pandas as pd

PAYMENT_MAP = {'CC': 'Credit Card', 'COD': 'Cash on Delivery'}

NUMERIC_COLS = ['Tenure', 'WarehouseToHome', 'HourSpendOnApp',
                'OrderAmountHikeFromlastYear', 'CouponUsed',
                'OrderCount', 'DaySinceLastOrder']
CATEG_COLS = ['PreferredLoginDevice', 'PreferredPaymentMode',
              'PreferedOrderCat', 'MaritalStatus']

def _handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Imputes medians for numerics, mode for categoricals."""
    print("Handling missing values...")
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    for col in CATEG_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    return df

def _standardize_formats(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes payment codes and device names."""
    print("Standardizing formats...")
    if 'PreferredPaymentMode' in df.columns:
        df['PreferredPaymentMode'] = df['PreferredPaymentMode'].replace(PAYMENT_MAP)
    if 'PreferredLoginDevice' in df.columns:
        df['PreferredLoginDevice'] = df['PreferredLoginDevice'].replace({
            'Phone': 'Mobile Phone'
        })
    return df

def _remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drops duplicate CustomerID rows keeping first occurrence."""
    print("Removing duplicates...")
    if 'CustomerID' in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=['CustomerID'], keep='first')
        print(f"  Removed {before - len(df)} duplicates")
    return df

def _fix_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Caps numeric outliers at 1st/99th percentile."""
    print("Fixing outliers...")
    for col in NUMERIC_COLS:
        if col in df.columns:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)
    return df

def _validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validates required columns are present."""
    print("Validating cleaned schema...")
    required = ['CustomerID', 'Churn'] + NUMERIC_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"  Warning: missing expected columns: {missing}")
    return df

def run_cleaning_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Orchestrates all cleaning steps sequentially."""
    print("Running Cleaning Pipeline...")
    df = _handle_missing_values(df)
    df = _standardize_formats(df)
    df = _remove_duplicates(df)
    df = _fix_outliers(df)
    df = _validate_schema(df)
    return df

if __name__ == '__main__':
    print("Testing Clean Module")
    dummy_df = pd.DataFrame()
    clean_df = run_cleaning_pipeline(dummy_df)
    print("Cleaning complete.")
