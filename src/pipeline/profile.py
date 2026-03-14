"""
Profiling module for StayWise ETL Pipeline.
Provides data quality checks and dataset profiling.
"""
import pandas as pd
from typing import Dict, Any

def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Generates profile statistics for a given DataFrame."""
    print("Profiling dataframe...")
    missing = df.isnull().sum()
    return {
        "rows": len(df),
        "columns": list(df.columns),
        "missing_counts": missing[missing > 0].to_dict(),
        "churn_rate_pct": round(df['Churn'].mean() * 100, 2) if 'Churn' in df.columns else None,
        "dtype_summary": df.dtypes.astype(str).to_dict(),
    }

def run_dq_rules(df: pd.DataFrame) -> Dict[str, Any]:
    """Runs data quality validation rules, returns structured report."""
    print("Running data quality rules...")
    critical_cols = ['CustomerID', 'Churn', 'Tenure', 'SatisfactionScore']
    failures = {}
    for col in critical_cols:
        if col not in df.columns:
            failures[col] = 'MISSING_COLUMN'
        elif df[col].isnull().any():
            failures[col] = f'{df[col].isnull().sum()} nulls'
    passed = len(failures) == 0
    return {'passed': passed, 'failures': failures, 'rows_checked': len(df)}

if __name__ == '__main__':
    print("Testing Profile Module")
    # Setup dummy data for test
    dummy_df = pd.DataFrame({"id": [1, 2], "val": [None, 4]})
    stats = profile_dataframe(dummy_df)
    print(f"Profile: {stats}")
    valid = run_dq_rules(dummy_df)
    print(f"DQ Rules Passed: {valid}")
