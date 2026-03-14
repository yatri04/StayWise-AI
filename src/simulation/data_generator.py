import os
import time
import argparse
import pandas as pd
import sqlite3
import random
from datetime import datetime
from faker import Faker
from apscheduler.schedulers.background import BackgroundScheduler
import warnings
warnings.filterwarnings('ignore')

from config.settings import STREAM_INTERVAL, STREAM_BATCH_SIZE, STREAMING_DIR, SQLITE_PATH

fake = Faker()

def generate_batch(batch_size=STREAM_BATCH_SIZE):
    """Generates exactly batch_size rows of simulated eCommerce customer data."""
    try:
        data = []
        for _ in range(batch_size):
            entry = {
                'CustomerID': fake.unique.random_int(min=100000, max=999999),
                'Tenure': random.randint(0, 50),
                'PreferredLoginDevice': random.choice(['Mobile Phone', 'Computer', 'Tablet']),
                'CityTier': random.choice([1, 2, 3]),
                'WarehouseToHome': random.randint(5, 100),
                'PreferredPaymentMode': random.choice(['Debit Card', 'Credit Card', 'E wallet', 'UPI', 'Cash on Delivery']),
                'Gender': random.choice(['Male', 'Female']),
                'HourSpendOnApp': round(random.uniform(0, 10), 1),
                'NumberOfDeviceRegistered': random.randint(1, 6),
                'PreferedOrderCat': random.choice(['Laptop & Accessory', 'Mobile', 'Fashion', 'Grocery', 'Others']),
                'SatisfactionScore': random.randint(1, 5),
                'MaritalStatus': random.choice(['Single', 'Married', 'Divorced']),
                'NumberOfAddress': random.randint(1, 15),
                'Complain': random.choice([0, 1]),
                'OrderAmountHikeFromlastYear': random.randint(10, 30),
                'CouponUsed': random.randint(0, 10),
                'OrderCount': random.randint(1, 20),
                'DaySinceLastOrder': random.randint(0, 30),
                'CashbackAmount': round(random.uniform(0, 350), 2),
                'Churn': random.choices([0, 1], weights=[0.83, 0.17])[0],
                'EventTimestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            }
            data.append(entry)
        return pd.DataFrame(data)
    except Exception as e:
        print(f"Error generating batch: {e}")
        return pd.DataFrame()

def ingest_batch_to_sqlite(df):
    """Appends DataFrame to 'bronze_stream_events' table in SQLite."""
    if df.empty:
        return False
        
    try:
        # Ensure directory exists just in case
        os.makedirs(os.path.dirname(SQLITE_PATH), exist_ok=True)
        
        with sqlite3.connect(SQLITE_PATH) as conn:
            df.to_sql('bronze_stream_events', conn, if_exists='append', index=False)
        return True
    except Exception as e:
        print(f"Error ingesting batch to SQLite: {e}")
        return False

def run_one_batch():
    """Generates 10 events, saves CSV to data/streaming/, and ingests to SQLite."""
    try:
        # Generate exactly `STREAM_BATCH_SIZE` rows
        df = generate_batch(STREAM_BATCH_SIZE)
        if df.empty:
            print("Failed to generate batch. Skipping...")
            return False

        # Generate timestamp string
        timestamp = datetime.now()
        timestamp_str = timestamp.strftime('%Y%m%d_%H%M%S')
        display_time = timestamp.strftime('%Y-%m-%d %H:%M:%S')

        # Save to CSV in streaming directory
        os.makedirs(STREAMING_DIR, exist_ok=True)
        csv_filename = f"batch_{timestamp_str}.csv"
        csv_path = os.path.join(STREAMING_DIR, csv_filename)
        df.to_csv(csv_path, index=False)
        
        # Prepare metadata for SQLite ingestion to match schemas.py
        df_db = df.copy()
        df_db['_source_file'] = csv_filename
        df_db['_batch_id'] = timestamp_str
        
        # Ingest to SQLite
        success = ingest_batch_to_sqlite(df_db)
        
        if success:
            print(f"[{display_time}] Batch of {len(df)} events -> data/streaming/{csv_filename} -> SQLite (bronze_stream_events)")
        else:
            print(f"[{display_time}] Batch of {len(df)} events -> data/streaming/{csv_filename} -> Failed to ingest to SQLite")
            
        return success
    except Exception as e:
        print(f"Error running batch: {e}")
        return False

def get_stream_stats():
    """Returns total rows ingested and last batch timestamp from SQLite.
    Robustly handles schema renames and silent failures for dashboard.
    """
    try:
        if not os.path.exists(SQLITE_PATH):
            return 0, "N/A"
            
        with sqlite3.connect(SQLITE_PATH) as conn:
            cursor = conn.cursor()
            
            # Check if table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='bronze_stream_events'")
            if not cursor.fetchone():
                return 0, "No Data"
            
            # Case-insensitive column search
            cursor.execute("PRAGMA table_info(bronze_stream_events)")
            cols = [col[1].lower() for col in cursor.fetchall()]
            
            if 'eventtimestamp' in cols:
                ts_col = 'EventTimestamp'
            elif 'timestamp' in cols:
                ts_col = 'timestamp'
            else:
                # No known timestamp column, return just the count
                cursor.execute("SELECT COUNT(*) FROM bronze_stream_events")
                return cursor.fetchone()[0], "N/A"
                
            cursor.execute(f"SELECT COUNT(*), MAX({ts_col}) FROM bronze_stream_events")
            result = cursor.fetchone()
            
            total_rows = result[0] if result[0] else 0
            last_timestamp = result[1] if result[1] else "None"
            
            return total_rows, last_timestamp
    except Exception:
        # Never return Error strings to the dashboard UI
        return 0, "N/A"

def start_background_scheduler(interval_seconds=STREAM_INTERVAL, batches=None, block=True, run_immediate=True):
    """Starts APScheduler with the given interval, optionally running for a set number of batches."""
    try:
        scheduler = BackgroundScheduler()
        
        # Add job
        scheduler.add_job(run_one_batch, 'interval', seconds=interval_seconds, id='data_stream_job')
        
        # Start the scheduler
        print(f"Starting BackgroundScheduler. Submitting batches every {interval_seconds} seconds.")
        scheduler.start()
        
        # If running in a script block for a specific number of batches
        if batches is not None:
            # Run one right immediately
            run_one_batch()
            
            # Wait for remaining batches
            for i in range(1, batches):
                time.sleep(interval_seconds)
                # Next run occurs via scheduler
                
            # Allow final job to finish fully
            time.sleep(2)
            scheduler.shutdown()
            print("Scheduler finished requested batches.")
        else:
            # Run indefinitely
            # Run one right immediately if requested
            if run_immediate:
                run_one_batch()
            if block:
                try:
                    # Sleep indefinitely
                    while True:
                        time.sleep(2)
                except (KeyboardInterrupt, SystemExit):
                    scheduler.shutdown()
                    print("Scheduler stopped.")
                
    except Exception as e:
        print(f"Error starting scheduler: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StayWise Data Generator")
    parser.add_argument("--interval", type=int, default=STREAM_INTERVAL, help="Interval between batches in seconds")
    parser.add_argument("--batches", type=int, default=None, help="Number of batches to generate before shutting down. Leave unset to run indefinitely.")
    parser.add_argument("--stats", action="store_true", help="Print current database stats and exit")
    
    args = parser.parse_args()
    
    if args.stats:
        rows, last_time = get_stream_stats()
        print(f"Total Rows Ingested: {rows}")
        print(f"Last Batch Timestamp: {last_time}")
    else:
        # If user explicitly specifies e.g. --batches 1, we still respect the interval arg for spacing
        start_background_scheduler(args.interval, args.batches)
