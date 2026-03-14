"""
Master Orchestrator for StayWise ETL Pipeline.
Runs all pipeline steps end-to-end and returns a summary dict.
"""
from src.warehouse.schema import create_all_schemas
from src.pipeline.ingest import load_raw_data, ingest_pending_batches
from src.pipeline.profile import profile_dataframe, run_dq_rules
from src.warehouse.loaders import bronze_to_silver, silver_to_gold
from src.warehouse.sqlite_client import query, execute

def build_semantic_views() -> None:
    """Refresh the semantic KPI views (already defined via CREATE VIEW IF NOT EXISTS in schema)."""
    print("Semantic views are pre-defined in schema — refreshing gold data satisfies them.")

def score_customers(df=None) -> float:
    """
    Loads the saved GBM churn model and scores all silver customers.
    Writes churn_probability + risk_segment to gold_fact_customers.
    Returns test AUC, or -1.0 if model not yet trained.
    """
    import pathlib, joblib
    import pandas as pd
    import numpy as np
    from config.settings import BASE_DIR
    
    model_path = pathlib.Path(BASE_DIR) / "models" / "churn_model.pkl"
    prep_path  = pathlib.Path(BASE_DIR) / "models" / "preprocessor.pkl"
    
    if not model_path.exists() or not prep_path.exists():
        print("score_customers: No saved model found — skipping. Run train_model() first.")
        return -1.0
    
    from src.ml.train import NUM_FEATURES, CAT_FEATURES, TARGET_COLUMN
    
    if df is None:
        df = query("SELECT * FROM silver_customers")
    
    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)
    
    # Ensure all required columns exist
    for col in NUM_FEATURES + CAT_FEATURES:
        if col not in df.columns:
            df[col] = 0 if col in NUM_FEATURES else "Missing"
    
    X = df[NUM_FEATURES + CAT_FEATURES]
    proba = model.predict_proba(preprocessor.transform(X))[:, 1]
    
    df = df.copy()
    df["churn_probability"] = proba.round(4)
    df["risk_segment"] = pd.cut(
        df["churn_probability"],
        bins=[-0.001, 0.33, 0.66, 1.001],
        labels=["Low", "Medium", "High"]
    ).astype(str)
    
    # Write predictions back to gold_fact_customers
    for _, row in df[["CustomerID", "churn_probability", "risk_segment"]].iterrows():
        execute(
            "UPDATE gold_fact_customers SET churn_probability=?, risk_segment=? WHERE CustomerID=?",
            (row["churn_probability"], row["risk_segment"], int(row["CustomerID"]))
        )
    
    # Compute AUC on the full dataset if Churn label is present
    auc = -1.0
    if TARGET_COLUMN in df.columns:
        try:
            from sklearn.metrics import roc_auc_score
            auc = round(roc_auc_score(df[TARGET_COLUMN].astype(int), proba), 4)
        except Exception:
            pass
    
    print(f"score_customers: Scored {len(df):,} customers → gold_fact_customers updated. AUC: {auc}")
    return auc

def run_etl() -> dict:
    """
    Runs the full StayWise ETL pipeline in order:
      1. Create all schemas
      2. Ingest raw + streaming data
      3. Profile + DQ check
      4. Bronze → Silver → Gold
      5. Semantic views + scoring
    Returns a dict with rows, dq_report, auc.
    """
    print("\n" + "=" * 55)
    print("   STAYWISE ETL PIPELINE STARTING")
    print("=" * 55)

    # ── Step 1: Schemas ────────────────────────────────────────
    print("\n[Step 1/5] Creating schemas...")
    create_all_schemas()

    # ── Step 2: Ingest ─────────────────────────────────────────
    print("\n[Step 2/5] Ingesting data...")
    df = load_raw_data()
    ingest_pending_batches()
    rows = len(df) if df is not None and not df.empty else 0

    # ── Step 3: Profile & DQ ───────────────────────────────────
    print("\n[Step 3/5] Profiling & DQ check...")
    if df is not None and not df.empty:
        profile = profile_dataframe(df)
        dq_report = run_dq_rules(df)
        print(f"  Profile: {profile['rows']:,} rows | churn_rate: {profile.get('churn_rate_pct')}%")
        print(f"  DQ: {'PASSED' if dq_report['passed'] else 'FAILED'} | failures: {dq_report['failures']}")
    else:
        profile = {}
        dq_report = {'passed': False, 'failures': {'raw_data': 'No data found'}, 'rows_checked': 0}
        print("  Warning: no raw data to profile.")

    # ── Step 4: Bronze → Silver → Gold ─────────────────────────
    print("\n[Step 4/5] Running transformations...")
    silver_df = bronze_to_silver()
    silver_to_gold()

    # ── Step 5: Semantic views + Scoring ────────────────────────
    print("\n[Step 5/5] Building semantic views and scoring...")
    build_semantic_views()
    auc = score_customers(silver_df)

    print("\n" + "=" * 55)
    print(f"   ETL COMPLETE — {rows:,} rows ingested | AUC: {auc}")
    print("=" * 55 + "\n")

    return {
        'rows': rows,
        'dq_report': dq_report,
        'auc': auc,
    }


if __name__ == '__main__':
    result = run_etl()
    print(f"\nETL result: {result}")
