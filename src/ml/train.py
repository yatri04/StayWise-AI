"""
StayWise ML Training Pipeline.
Uses ColumnTransformer, SMOTE, and GradientBoostingClassifier.
"""
import pandas as pd
import pathlib
import pickle
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier
from config.settings import BASE_DIR, TARGET_COLUMN, TEST_SIZE

# Define Model Paths
MODEL_DIR = pathlib.Path(BASE_DIR) / "models"
MODEL_PATH = MODEL_DIR / "churn_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"

NUM_FEATURES = [
    'Tenure', 'CityTier', 'WarehouseToHome', 'HourSpendOnApp',
    'NumberOfDeviceRegistered', 'SatisfactionScore', 'NumberOfAddress',
    'Complain', 'OrderAmountHikeFromlastYear', 'CouponUsed',
    'OrderCount', 'DaySinceLastOrder', 'CashbackAmount',
    'EngagementScore', 'IsNewCustomer', 'HasComplaint', 'IsLapsing'
]

CAT_FEATURES = [
    'PreferredLoginDevice', 'PreferredPaymentMode',
    'Gender', 'PreferedOrderCat', 'MaritalStatus'
]

def build_preprocessor() -> ColumnTransformer:
    """Builds the scikit-learn preprocessing pipeline for numeric and categorical features."""
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, NUM_FEATURES),
            ('cat', cat_pipeline, CAT_FEATURES)
        ],
        remainder='drop'  # drop any other columns (like CustomerID, Churn)
    )
    return preprocessor

def train_model(df: pd.DataFrame):
    """
    Trains GBM with SMOTE.
    Saves churn_model.pkl and preprocessor.pkl to the models directory.
    Returns (model, preprocessor, X_test_pp, y_test)
    """
    import joblib
    from sklearn.metrics import roc_auc_score
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        raise ImportError("Required package missing. Run: pip install imbalanced-learn")

    print(f"Preparing data for {len(NUM_FEATURES)} numeric and {len(CAT_FEATURES)} categorical features...")
    
    # Ensure all required columns exist (fill missing with None/NaN so SimpleImputer can handle it if needed)
    for col in NUM_FEATURES + CAT_FEATURES:
        if col not in df.columns:
            df[col] = float('nan') if col in NUM_FEATURES else 'Missing'

    # 1. X and y definitions
    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    # 2. Train/Test Split (stratify=y, test_size=0.2)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=42, stratify=y
    )

    # 3. Preprocessing (fit_transform on X_train only, transform on X_test)
    print("Fitting preprocessor...")
    preprocessor = build_preprocessor()
    X_train_pp = preprocessor.fit_transform(X_train)
    X_test_pp = preprocessor.transform(X_test)

    # 4. SMOTE (on X_train_pp only)
    print(f"Applying SMOTE to training data (before: {len(X_train_pp)} rows)...")
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_pp, y_train)
    print(f"After SMOTE: {len(X_train_sm)} rows.")

    # 5. Train GBM
    print("Training GradientBoostingClassifier...")
    model = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
    )
    model.fit(X_train_sm, y_train_sm)

    # Save to disk using joblib
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # 6. Save model
    joblib.dump(model, MODEL_PATH)
    # 7. Save preprocessor
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    print(f"Saved model to {MODEL_PATH.name}")
    print(f"Saved preprocessor to {PREPROCESSOR_PATH.name}")

    # 9. Return tuple
    return model, preprocessor, X_test_pp, y_test

def cross_validate_model(df: pd.DataFrame):
    """
    Performs exactly 5-fold Stratified cross-validation.
    Wraps the Preprocessor, SMOTE, and GBM in an imblearn Pipeline 
    to guarantee zero data leakage between folds.
    """
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    import numpy as np

    print("Setting up zero-leakage CV pipeline...")
    
    # Fill missing before defining X to avoid dropping rows
    for col in NUM_FEATURES + CAT_FEATURES:
        if col not in df.columns:
            df[col] = float('nan') if col in NUM_FEATURES else 'Missing'

    X = df[NUM_FEATURES + CAT_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    # Imblearn Pipeline is required so SMOTE only applies to the train fold during CV
    pipeline = ImbPipeline([
        ('preprocessor', build_preprocessor()),
        ('smote', SMOTE(random_state=42)),
        ('gbm', GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42
        ))
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print("Running 5-Fold Cross Validation (Scoring: ROC-AUC)...")
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)

    print("\n" + "="*40)
    print("🎯 CROSS-VALIDATION RESULTS (ROC-AUC)")
    print("="*40)
    for i, score in enumerate(scores, 1):
        print(f"Fold {i}: {score:.4f}")
    
    mean_auc = np.mean(scores)
    std_auc = np.std(scores)
    print("-"*40)
    print(f"Mean AUC: {mean_auc:.4f} ± {std_auc:.4f}")
    print("="*40 + "\n")

    assert mean_auc > 0.90, f"CV AUC below threshold! Got {mean_auc:.4f}"
    return scores

def verify_saved_model(df: pd.DataFrame):
    """
    Reloads saved joblib files and smoke tests prediction pipeline.
    Ensures preprocessor and model are valid and return valid probabilities.
    """
    import joblib
    
    # 1. Check if files exist
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        print("FileNotFoundError: Model or preprocessor missing. Please run `train_model(df)` first.")
        return False
        
    print(f"Loading {MODEL_PATH.name} and {PREPROCESSOR_PATH.name}...")
    
    # 2. Load files
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    
    # 3. Score 5 sample rows
    sample = df.sample(5, random_state=42).copy()
    
    for col in NUM_FEATURES + CAT_FEATURES:
        if col not in sample.columns:
            sample[col] = float('nan') if col in NUM_FEATURES else 'Missing'
            
    X_sample = sample[NUM_FEATURES + CAT_FEATURES]
    
    X_pp = preprocessor.transform(X_sample)
    probas = model.predict_proba(X_pp)[:, 1]
    
    # Confirm all probas in [0, 1]
    if not (all(p >= 0.0 and p <= 1.0 for p in probas)):
        raise AssertionError("AssertionError: Model returned probabilities outside [0, 1] range! Model is corrupt — retrain.")
    
    # 4. Success
    print(f"Reload OK — sample probas: {probas.round(4).tolist()}")
    return True

if __name__ == '__main__':
    from src.warehouse.sqlite_client import query
    print("Loading silver data...")
    df = query('SELECT * FROM silver_customers')
    
    # Verify preprocessor shape before full training
    print("Verifying preprocessor...")
    pre = build_preprocessor()
    X_pp = pre.fit_transform(df[NUM_FEATURES + CAT_FEATURES])
    assert X_pp.shape[1] == 22, f"Got {X_pp.shape[1]} columns, expected 22"
    print("Preprocessor shape OK:", X_pp.shape)
    
    train_model(df)
