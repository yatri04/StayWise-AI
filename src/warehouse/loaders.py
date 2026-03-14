"""
Warehouse Loaders for StayWise ETL Pipeline.
Moves data between Bronze → Silver → Gold layers in SQLite.
"""
import pandas as pd
from src.warehouse.sqlite_client import query, load_df, execute_many

def bronze_to_silver() -> pd.DataFrame:
    """Read bronze (raw + streaming), clean, write to silver_customers."""
    from src.pipeline.clean import run_cleaning_pipeline
    from src.pipeline.transform import run_transform_pipeline
    
    df_raw = query('SELECT * FROM bronze_raw_customers')
    df_stream = query('SELECT * FROM bronze_stream_events')
    
    # Concatenate both sources
    df = pd.concat([df_raw, df_stream], ignore_index=True)
    
    # Drop technical columns to normalize schema before cleaning
    tech_cols = ['_ingested_at', '_source_file', '_batch_id', 'EventTimestamp']
    df = df.drop(columns=[c for c in tech_cols if c in df.columns])
    
    df = run_cleaning_pipeline(df)
    df = run_transform_pipeline(df)
    load_df(df, 'silver_customers', mode='replace')
    print(f'silver_customers loaded: {len(df):,} rows')
    return df

def silver_to_gold() -> None:
    """Populate dimension tables and fact_customers from silver."""
    df = query('SELECT * FROM silver_customers')
    
    # dim_payment
    modes = df['PreferredPaymentMode'].unique()
    pay   = pd.DataFrame({'payment_sk': range(len(modes)), 'payment_mode': modes,
        'is_digital': [1 if m in ['Credit Card','Debit Card','UPI','E wallet'] else 0
                       for m in modes],
        'category':   ['Digital' if m in ['Credit Card','Debit Card','UPI','E wallet']
                        else 'Cash' for m in modes]})
    load_df(pay, 'gold_dim_payment', mode='replace')
    
    # dim_device
    devs = df['PreferredLoginDevice'].unique()
    dev  = pd.DataFrame({'device_sk': range(len(devs)), 'device_name': devs,
        'device_type': ['Mobile' if 'Mobile' in d else 'Desktop' for d in devs]})
    load_df(dev, 'gold_dim_device', mode='replace')
    
    # dim_city
    city = pd.DataFrame({'city_sk': [0, 1, 2], 'tier': [1, 2, 3],
        'tier_label': ['Metro', 'Tier-2', 'Tier-3'], 'is_metro': [1, 0, 0]})
    load_df(city, 'gold_dim_city', mode='replace')
    
    # fact_customers — join silver with dimensions
    fact = df.merge(pay[['payment_sk', 'payment_mode']],
                    left_on='PreferredPaymentMode', right_on='payment_mode', how='left')
    fact = fact.merge(dev[['device_sk', 'device_name']],
                      left_on='PreferredLoginDevice', right_on='device_name', how='left')
    fact = fact.merge(city[['city_sk', 'tier']],
                      left_on='CityTier', right_on='tier', how='left')
    fact['customer_sk'] = range(len(fact))
    
    # Preserve ML scores if table exists
    from src.warehouse.sqlite_client import table_exists
    if table_exists('gold_fact_customers'):
        try:
            old_gold = query('SELECT CustomerID, churn_probability, risk_segment, cluster_id FROM gold_fact_customers')
            old_gold = old_gold.drop_duplicates(subset=['CustomerID'])
            fact = fact.merge(old_gold, on='CustomerID', how='left')
        except Exception:
            pass
            
    # Guarantee ML columns exist in the dataframe schema, otherwise the table recreation will omit them
    for ml_col in ['churn_probability', 'risk_segment', 'cluster_id']:
        if ml_col not in fact.columns:
            fact[ml_col] = None
            
    keep = ['customer_sk', 'CustomerID', 'payment_sk', 'device_sk', 'city_sk',
            'Tenure', 'HourSpendOnApp', 'SatisfactionScore', 'Complain',
            'OrderCount', 'CouponUsed', 'DaySinceLastOrder', 'CashbackAmount',
            'EngagementScore', 'Churn', 'churn_probability', 'risk_segment', 'cluster_id']
            
    load_df(fact[[c for c in keep if c in fact.columns]], 'gold_fact_customers', mode='replace')
    print('Gold layer loaded')
