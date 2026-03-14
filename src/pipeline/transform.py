"""
Transformation module for StayWise ETL Pipeline.
Generates advanced features and aggregates metrics for gold layer.
"""
import pandas as pd

def _create_tenure_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Creates categorical tenure buckets from continuous tenure."""
    print("Creating tenure groups...")
    if 'Tenure' not in df.columns:
        return df
    bins   = [-1, 3, 6, 12, 24, float('inf')]
    labels = ['0-3m', '3-6m', '6-12m', '1-2yr', '2yr+']
    df['TenureGroup'] = pd.cut(df['Tenure'], bins=bins, labels=labels).astype(str)
    return df

def _calculate_engagement_score(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates engagement score based on app usage and order frequency."""
    print("Calculating engagement scores...")
    df['EngagementScore'] = (
        df.get('HourSpendOnApp',  pd.Series(0, index=df.index)).fillna(0) * 0.4 +
        df.get('OrderCount',      pd.Series(0, index=df.index)).fillna(0) * 0.4 +
        df.get('CouponUsed',      pd.Series(0, index=df.index)).fillna(0) * 0.2
    ).round(4)
    return df

def _flag_lapsing_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Flags customers at high risk of sudden churn based on activity gaps."""
    print("Flagging lapsing customers...")
    df['IsNewCustomer'] = (df['Tenure'] <= 6).astype(int)   if 'Tenure'            in df.columns else 0
    df['HasComplaint']  = df['Complain'].fillna(0).astype(int) if 'Complain'         in df.columns else 0
    df['IsLapsing']     = (df['DaySinceLastOrder'] >= 20).astype(int) if 'DaySinceLastOrder' in df.columns else 0
    return df

def _generate_aggregates(df: pd.DataFrame) -> dict:
    """Generates aggregate metrics for the analytical views."""
    print("Generating aggregation metrics...")
    return {
        'total_rows': len(df),
        'churn_rate': round(df['Churn'].mean() * 100, 2) if 'Churn' in df.columns else None
    }

def run_transform_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Orchestrates all transformation steps sequentially."""
    print("Running Transformation Pipeline...")
    df = _create_tenure_groups(df)
    df = _calculate_engagement_score(df)
    df = _flag_lapsing_customers(df)
    _generate_aggregates(df)
    return df

if __name__ == '__main__':
    print("Testing Transform Module")
    dummy_df = pd.DataFrame()
    transformed_df = run_transform_pipeline(dummy_df)
    print("Transformation complete.")
