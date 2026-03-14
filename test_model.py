import warnings
warnings.filterwarnings('ignore')

from src.warehouse.sqlite_client import query
from src.ml.train import train_model
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

print("Fetching data from silver_customers...")
df = query('SELECT * FROM silver_customers')

print("\nStarting model training...")
model, preprocessor, X_test_pp, y_test = train_model(df)

print("\nPredicting on test set...")
y_pred = model.predict(X_test_pp)
y_proba = model.predict_proba(X_test_pp)[:, 1]

print('\n' + '='*50)
print('🚀 MODEL EVALUATION ON TEST SET (20%)')
print('='*50)
print(f'AUC-ROC Score: {roc_auc_score(y_test, y_proba):.4f}')
print(f'Accuracy:      {accuracy_score(y_test, y_pred):.4f}')
print('-'*50)
print(classification_report(y_test, y_pred))
print('='*50)
