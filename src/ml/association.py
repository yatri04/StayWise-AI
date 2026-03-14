"""
Association Rules module for StayWise ML pipeline.
Mines frequent patterns in customer behavior using mlxtend.
"""
import pandas as pd

RULE_FEATURES = [
    'PreferredLoginDevice', 'CityTier', 'PreferredPaymentMode',
    'Gender', 'PreferedOrderCat', 'MaritalStatus',
    'TenureGroup', 'IsNewCustomer', 'HasComplaint', 'IsLapsing', 'Churn'
]

def run_association_rules(df: pd.DataFrame,
                           min_support: float = 0.05,
                           min_confidence: float = 0.4) -> pd.DataFrame:
    """Mine association rules from customer data. Returns sorted rules DataFrame."""
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
        from mlxtend.preprocessing import TransactionEncoder
    except ImportError:
        raise ImportError("Run: pip install mlxtend")

    print(f"Mining association rules (support≥{min_support}, confidence≥{min_confidence})...")

    # Prepare bucket columns (all as strings)
    avail = [c for c in RULE_FEATURES if c in df.columns]
    bucket_df = df[avail].copy().astype(str)

    # One-hot encode
    transactions = [
        [f"{col}={val}" for col, val in row.items()]
        for _, row in bucket_df.iterrows()
    ]
    te = TransactionEncoder()
    te_array = te.fit_transform(transactions)
    ohe_df = pd.DataFrame(te_array, columns=te.columns_)

    # Apriori
    frequent = apriori(ohe_df, min_support=min_support, use_colnames=True)
    if frequent.empty:
        print("  No frequent itemsets found — try lowering min_support.")
        return pd.DataFrame()

    rules = association_rules(frequent, metric='confidence', min_threshold=min_confidence)
    if rules.empty:
        print("  No rules found — try lowering min_confidence.")
        return pd.DataFrame()

    rules['antecedents'] = rules['antecedents'].apply(lambda x: ', '.join(sorted(x)))
    rules['consequents'] = rules['consequents'].apply(lambda x: ', '.join(sorted(x)))
    rules = rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
    rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)

    print(f"  Found {len(rules)} rules.")
    return rules
