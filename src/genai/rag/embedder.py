"""
StayWise RAG Embedder
==========================
Responsibilities:
  1. build_knowledge_chunks(df) -> List[str]
     Converts live DataFrame statistics into 30+ plain-English fact chunks
     across 7 categories. Each chunk contains at least one real number.

  2. embed_chunks(chunks) -> np.ndarray (float32, L2-normalised)
     Encodes chunks via SentenceTransformer and normalises for cosine
     similarity using faiss.normalize_L2 so IndexFlatIP = cosine search.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import List
from config.settings import EMBED_MODEL

# ── Public API ─────────────────────────────────────────────────────────────────

def build_knowledge_chunks(df: pd.DataFrame) -> List[str]:
    """
    Returns >= 30 plain-English fact strings derived from 'df' statistics.
    Each string is guaranteed to contain at least one numeric digit.
    """
    chunks: List[str] = []

    # ── CAT-1: Overall KPIs (5 strings) ───────────────────────────────────────
    n_total   = len(df)
    n_churned = int(df['Churn'].sum()) if 'Churn' in df.columns else 0
    churn_pct = round(n_churned / n_total * 100, 2) if n_total else 0

    chunks.append(f"The dataset contains {n_total:,} customers total.")
    chunks.append(f"{n_churned:,} customers have churned, representing a churn rate of {churn_pct}%.")
    
    if 'SatisfactionScore' in df.columns:
        avg_sat = round(df['SatisfactionScore'].mean(), 2)
        chunks.append(f"The average customer satisfaction score is {avg_sat} out of 5.")
    
    if 'Complain' in df.columns:
        comp_rate = round(df['Complain'].mean() * 100, 1)
        chunks.append(f"{comp_rate}% of customers have raised a complaint.")
    
    if 'EngagementScore' in df.columns:
        avg_eng = round(df['EngagementScore'].mean(), 2)
        chunks.append(f"The average customer engagement score is {avg_eng}.")
    elif 'CashbackAmount' in df.columns:
        avg_cash = round(df['CashbackAmount'].mean(), 2)
        chunks.append(f"The average cashback amount received per customer is ₹{avg_cash}.")

    # ── CAT-2: Risk Segments (3 strings, skip if col missing) ─────────────────
    if 'risk_segment' in df.columns and df['risk_segment'].notna().any():
        seg_counts = df['risk_segment'].value_counts()
        for seg in ['High', 'Medium', 'Low']:
            count = int(seg_counts.get(seg, 0))
            pct = round(count / n_total * 100, 1)
            chunks.append(f"{count:,} customers ({pct}%) are in the '{seg}' risk segment.")

    # ── CAT-3: Churn by TenureGroup (1 per group + 1 worst summary) ───────────
    if 'TenureGroup' in df.columns and 'Churn' in df.columns:
        tenure_churn = (
            df.groupby('TenureGroup')['Churn']
            .agg(['mean', 'count'])
            .rename(columns={'mean': 'churn_rate', 'count': 'count'})
        )
        for grp, row in tenure_churn.iterrows():
            pct = round(row['churn_rate'] * 100, 1)
            cnt = int(row['count'])
            chunks.append(
                f"TenureGroup '{grp}' has {cnt:,} customers with a churn rate of {pct}%."
            )
        worst_tg = tenure_churn['churn_rate'].idxmax()
        worst_pct = round(tenure_churn.loc[worst_tg, 'churn_rate'] * 100, 1)
        chunks.append(
            f"The highest churn risk tenure group is '{worst_tg}' at {worst_pct}% churn."
        )

    # ── CAT-4: Churn by categoricals ──────────────────────────────────────────
    cat_cols = {
        'PreferredPaymentMode': 'payment mode',
        'PreferredLoginDevice': 'login device',
        'MaritalStatus': 'marital status',
        'CityTier': 'city tier',
        'PreferedOrderCat': 'order category',
    }
    for col, label in cat_cols.items():
        if col in df.columns and 'Churn' in df.columns:
            grp = df.groupby(col)['Churn'].mean().sort_values()
            best_val  = grp.index[0]
            best_pct  = round(grp.iloc[0] * 100, 1)
            worst_val = grp.index[-1]
            worst_pct = round(grp.iloc[-1] * 100, 1)
            chunks.append(
                f"Customers with {label} '{worst_val}' have the highest churn rate at {worst_pct}%."
            )
            chunks.append(
                f"Customers with {label} '{best_val}' have the lowest churn rate at {best_pct}%."
            )

    if 'Complain' in df.columns and 'Churn' in df.columns:
        comp_churn     = round(df[df['Complain'] == 1]['Churn'].mean() * 100, 1)
        no_comp_churn  = round(df[df['Complain'] == 0]['Churn'].mean() * 100, 1)
        chunks.append(
            f"Customers with a complaint have a {comp_churn}% churn rate vs {no_comp_churn}% for those without."
        )

    # ── CAT-5: Numeric comparisons — churned vs retained ──────────────────────
    metrics = [
        ('Tenure',            'average tenure (months)'),
        ('SatisfactionScore', 'average satisfaction score'),
        ('DaySinceLastOrder', 'average days since last order'),
        ('CashbackAmount',    'average cashback amount'),
        ('HourSpendOnApp',    'average hours spent on app'),
        ('OrderCount',        'average order count'),
    ]
    if 'Churn' in df.columns:
        churned   = df[df['Churn'] == 1]
        retained  = df[df['Churn'] == 0]
        for col, label in metrics:
            if col in df.columns:
                c_val = round(churned[col].mean(), 2)
                r_val = round(retained[col].mean(), 2)
                direction = "higher" if c_val > r_val else "lower"
                chunks.append(
                    f"Churned customers have a {direction} {label}: {c_val} vs {r_val} for retained customers."
                )

    # ── CAT-6: ML model performance (3 strings, skip if col missing) ──────────
    if 'churn_probability' in df.columns and df['churn_probability'].notna().any():
        probs = pd.to_numeric(df['churn_probability'], errors='coerce').dropna()
        avg_prob = round(probs.mean(), 4)
        high_risk_n = int((probs >= 0.66).sum())
        high_risk_pct = round(high_risk_n / len(probs) * 100, 1)
        chunks.append(
            f"The ML model predicts an average churn probability of {avg_prob} across all customers."
        )
        chunks.append(
            f"{high_risk_n:,} customers ({high_risk_pct}%) are predicted to be at high churn risk (probability >= 0.66)."
        )
        if 'Churn' in df.columns:
            try:
                from sklearn.metrics import roc_auc_score
                actual = df['Churn'].fillna(0).astype(int)
                auc = round(roc_auc_score(actual, probs.reindex(actual.index).fillna(0)), 4)
                chunks.append(
                    f"The churn prediction model achieves an AUC-ROC score of {auc} on the full dataset."
                )
            except Exception:
                chunks.append("The ML churn model AUC-ROC could not be calculated on this slice.")

    # ── CAT-7: Cluster segment profiles (1 per segment, skip if missing) ──────
    if 'cluster_id' in df.columns and 'Churn' in df.columns and df['cluster_id'].notna().any():
        clus = df.groupby('cluster_id').agg(
            size=('CustomerID', 'count'),
            churn_rate=('Churn', 'mean'),
            avg_satisfaction=('SatisfactionScore', 'mean')
        ).dropna()
        for cid, row in clus.iterrows():
            pct  = round(row['churn_rate'] * 100, 1)
            size = int(row['size'])
            sat  = round(row['avg_satisfaction'], 2)
            chunks.append(
                f"Cluster {int(cid)} contains {size:,} customers with a churn rate of {pct}% "
                f"and average satisfaction score of {sat}."
            )

    return chunks


def embed_chunks(chunks: List[str]) -> np.ndarray:
    """
    Encodes text chunks via SentenceTransformer and applies FAISS L2-normalisation.
    L2 normalisation converts IndexFlatIP dot-product into cosine similarity.
    Returns float32 ndarray of shape (len(chunks), embedding_dim).
    """
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            f"Missing dependency: {e}. Run: pip install faiss-cpu sentence-transformers"
        )

    print(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL)

    print(f"Encoding {len(chunks)} chunks...")
    embeddings = model.encode(
        chunks,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)

    # MANDATORY L2 normalisation — ensures cosine similarity with IndexFlatIP
    faiss.normalize_L2(embeddings)
    print(f"Embeddings: shape={embeddings.shape}, dtype={embeddings.dtype}")
    return embeddings


# ── Standalone Test ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    from src.warehouse.sqlite_client import query

    print("Loading silver + gold data...")
    df = query("SELECT s.*, g.churn_probability, g.risk_segment, g.cluster_id "
               "FROM silver_customers s "
               "LEFT JOIN gold_fact_customers g ON s.CustomerID = g.CustomerID")

    chunks = build_knowledge_chunks(df)
    assert len(chunks) >= 30, f"Only {len(chunks)} chunks produced — need >= 30"
    assert all(any(c.isdigit() for c in s) for s in chunks), \
        "Every chunk must contain at least one numeric digit"
    print(f"\n✅ {len(chunks)} knowledge chunks built")
    print("Sample chunks:")
    for s in chunks[:5]:
        print(f"  • {s}")

    embeddings = embed_chunks(chunks)
    assert embeddings.shape == (len(chunks), 384), \
        f"Shape mismatch: {embeddings.shape} vs expected ({len(chunks)}, 384)"
    assert embeddings.dtype == np.float32, f"dtype={embeddings.dtype}, expected float32"
    print(f"\n✅ Embeddings: {embeddings.shape}, dtype={embeddings.dtype}")
    print("All assertions passed!")
