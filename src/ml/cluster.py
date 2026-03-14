"""
Clustering module for StayWise ML pipeline.
K-Means customer segmentation with PCA visualization.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

CLUSTER_FEATURES = [
    'Tenure', 'HourSpendOnApp', 'OrderCount', 'CouponUsed',
    'DaySinceLastOrder', 'CashbackAmount', 'SatisfactionScore',
    'Complain', 'EngagementScore'
]

def train_clusters(df: pd.DataFrame, n_clusters: int = 4) -> dict:
    """Run K-Means clustering on silver customers. Returns cluster assignments and PCA coords."""
    print(f"Running K-Means clustering (k={n_clusters})...")
    available = [c for c in CLUSTER_FEATURES if c in df.columns]
    X = df[available].fillna(0)

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # K-Means
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)

    # PCA for 2D visualization
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    variance_explained = pca.explained_variance_ratio_

    # Build result DataFrame
    result_df = df[['CustomerID'] + [c for c in ['Churn', 'TenureGroup', 'MaritalStatus'] if c in df.columns]].copy()
    result_df['cluster_label'] = labels
    result_df['pca_x'] = coords[:, 0]
    result_df['pca_y'] = coords[:, 1]

    # Cluster profiles
    profile_df = df.copy()
    profile_df['cluster_label'] = labels
    profile_cols = [c for c in CLUSTER_FEATURES + ['Churn'] if c in profile_df.columns]
    profiles = (
        profile_df.groupby('cluster_label')[profile_cols]
        .agg(['mean', 'count'])
        .round(3)
    )

    # Churn rate per cluster
    churn_rate = (
        profile_df.groupby('cluster_label')['Churn']
        .mean().mul(100).round(2).reset_index()
    )
    churn_rate.columns = ['cluster_label', 'churn_rate']
    churn_rate['size'] = profile_df.groupby('cluster_label').size().values

    # Update gold layer cluster_id
    _save_clusters(result_df[['CustomerID', 'cluster_label']])

    print(f"Clustering complete — variance explained: {variance_explained.sum():.2%}")
    return {
        'scatter_df': result_df,
        'profiles': profile_df.groupby('cluster_label')[profile_cols].mean().round(3).reset_index(),
        'churn_rate': churn_rate,
        'variance_explained': variance_explained,
        'n_clusters': n_clusters,
    }

def _save_clusters(df: pd.DataFrame):
    """Write cluster_id assignments to gold_fact_customers."""
    from src.warehouse.sqlite_client import execute
    for _, row in df.iterrows():
        execute(
            "UPDATE gold_fact_customers SET cluster_id=? WHERE CustomerID=?",
            (int(row['cluster_label']), int(row['CustomerID']))
        )
    print(f"Saved {len(df):,} cluster assignments to gold_fact_customers.")
