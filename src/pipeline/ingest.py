"""
Ingestion module for StayWise ETL Pipeline.
Handles loading raw data and streamed batches into the warehouse Bronze layer.
"""
import pandas as pd
import os, glob
from datetime import datetime
from src.warehouse.sqlite_client import load_df, query
from config.settings import RAW_DATA_PATH, STREAMING_DIR

def load_raw_data() -> pd.DataFrame:
    """Load Excel dataset into bronze_raw_customers."""
    # Resolve path — settings may use pathlib.Path or underscored filenames
    actual_path = str(RAW_DATA_PATH)
    if not os.path.exists(actual_path):
        # Try with spaces instead of underscores (common local filename variant)
        alt_path = actual_path.replace('_', ' ')
        if os.path.exists(alt_path):
            actual_path = alt_path
        else:
            print(f"Error: Raw Data file not found at {RAW_DATA_PATH}")
            print("Please download 'E_Commerce_Dataset.xlsx' from Kaggle and place it in 'data/raw/'")
            return pd.DataFrame()
        
    df = pd.read_excel(actual_path, sheet_name='E Comm')
    df['_source_file'] = os.path.basename(actual_path)
    df['_batch_id']    = f'excel_{datetime.utcnow().strftime("%Y%m%d")}'
    load_df(df, 'bronze_raw_customers', mode='replace')
    print(f'Ingested {len(df):,} rows from Excel → bronze_raw_customers')
    return df

def ingest_pending_batches() -> int:
    """Ingest unprocessed streaming CSVs into bronze_raw_customers."""
    csvs  = sorted(glob.glob(f'{STREAMING_DIR}/batch_*.csv'))
    total = 0
    for path in csvs:
        df = pd.read_csv(path)
        df['_source_file'] = os.path.basename(path)
        df['_batch_id']    = os.path.basename(path).replace('.csv','')
        
        # Ensure schema alignment for bronze_stream_events
        allowed_cols = [
            'CustomerID', 'Tenure', 'PreferredLoginDevice', 'CityTier',
            'WarehouseToHome', 'PreferredPaymentMode', 'Gender', 'HourSpendOnApp',
            'NumberOfDeviceRegistered', 'PreferedOrderCat', 'SatisfactionScore',
            'MaritalStatus', 'NumberOfAddress', 'Complain', 'OrderAmountHikeFromlastYear',
            'CouponUsed', 'OrderCount', 'DaySinceLastOrder', 'CashbackAmount',
            'Churn', 'EventTimestamp', '_source_file', '_batch_id'
        ]
        
        cols_to_keep = [c for c in df.columns if c in allowed_cols]
        clean_batch = df[cols_to_keep]
        
        # Note: Appending to bronze_stream_events (as defined in schema.py)
        load_df(clean_batch, 'bronze_stream_events', mode='append')
        total += len(clean_batch)
        
        # Remove the file after processing
        os.remove(path)
        
    print(f'Ingested {total} streaming rows from {len(csvs)} CSV batches')
    return total

if __name__ == '__main__':
    print("Testing Ingest Module")
    df = load_raw_data()
    print(f"Rows ingested: {len(df)}")
    
    # Verify in DB
    result = query('SELECT COUNT(*) as cnt FROM bronze_raw_customers')
    print(f"DB Result: {result.to_dict('records')}")
    
    print("\nTesting Streaming Ingest...")
    ingest_pending_batches()
