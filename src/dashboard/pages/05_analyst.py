"""
Analyst Page — StayWise Dashboard.
Persona-driven KPIs + ML model metrics, feature importance, confusion matrix,
churn probability, and segment analysis.
"""
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from src.warehouse.sqlite_client import query
from src.dashboard.components.kpi_renderer import render_kpi_cards

st.set_page_config(page_title="Analyst View", layout="wide")
st.title("🔬 Analyst — Model Insights & Segments")
st.caption("Persona-driven KPIs, model performance, feature drivers, and churn segment analysis.")

# ── Persona KPI Cards ─────────────────────────────────────────────────────────
st.subheader("📐 Analyst KPIs")
kpi_values = render_kpi_cards('analyst')

st.divider()

# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def load_silver():
    return query("SELECT * FROM silver_customers")

@st.cache_data(ttl=300)
def load_gold():
    return query("SELECT * FROM gold_fact_customers")

try:
    silver = load_silver()
    gold   = load_gold()
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# ── Section 1: ML Metric Cards ────────────────────────────────────────────────
st.subheader("🎯 Model Performance Metrics")

has_predictions = (
    'churn_probability' in gold.columns and
    gold['churn_probability'].notna().any()
)

if has_predictions:
    from sklearn.metrics import (
        roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
    )
    probs  = pd.to_numeric(gold['churn_probability'], errors='coerce').fillna(0).astype(float)
    actual = gold['Churn'].fillna(0).astype(int)
    preds  = (probs >= 0.5).astype(int)

    auc       = round(roc_auc_score(actual, probs), 4)
    accuracy  = round(accuracy_score(actual, preds), 4)
    precision = round(precision_score(actual, preds, zero_division=0), 4)
    recall    = round(recall_score(actual, preds, zero_division=0), 4)
    f1        = round(f1_score(actual, preds, zero_division=0), 4)
else:
    auc = accuracy = precision = recall = f1 = None
    st.info("🤖 ML model not yet trained — showing placeholder metrics. Run `score_customers()` to populate.")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("AUC",       f"{auc:.4f}"       if auc       is not None else "—",
          delta=f"{auc - 0.9:+.4f} vs target" if auc is not None else None,
          delta_color="normal" if (auc or 0) >= 0.9 else "inverse")
c2.metric("Accuracy",  f"{accuracy:.4f}"  if accuracy  is not None else "—")
c3.metric("Precision", f"{precision:.4f}" if precision is not None else "—")
c4.metric("Recall",    f"{recall:.4f}"    if recall    is not None else "—")
c5.metric("F1 Score",  f"{f1:.4f}"        if f1        is not None else "—")

st.divider()

# ── Section 2: Feature Importance ─────────────────────────────────────────────
st.subheader("🔍 Feature Importance (Top 10)")

numeric_cols = silver.select_dtypes('number').columns.tolist()
exclude      = ['CustomerID', 'Churn', 'IsNewCustomer', 'HasComplaint', 'IsLapsing']
feat_cols    = [c for c in numeric_cols if c not in exclude]

if 'Churn' in silver.columns and feat_cols:
    corr = silver[feat_cols + ['Churn']].corr()['Churn'].drop('Churn').abs()
    top10 = corr.nlargest(10).reset_index()
    top10.columns = ['Feature', 'Importance']
    top10 = top10.sort_values('Importance')

    fig_fi = px.bar(
        top10, x='Importance', y='Feature', orientation='h',
        title='Feature Correlation with Churn (proxy importance)',
        color='Importance', color_continuous_scale='Blues',
        text='Importance',
    )
    fig_fi.update_traces(texttemplate='%{text:.3f}', textposition='outside')
    fig_fi.update_layout(
        height=420, margin=dict(l=180, r=60, t=50, b=40),
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'), showlegend=False,
    )
    st.plotly_chart(fig_fi, use_container_width=True)

st.divider()

# ── Section 3 + 4: Confusion Matrix & Histogram side by side ─────────────────
col_cm, col_hist = st.columns(2)

with col_cm:
    st.subheader("🔲 Confusion Matrix")
    if has_predictions:
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(actual, preds)
        fig_cm = px.imshow(
            cm, text_auto=True, color_continuous_scale='Blues',
            labels=dict(x='Predicted', y='Actual'),
            x=['Not Churned', 'Churned'], y=['Not Churned', 'Churned'],
            title='Confusion Matrix',
        )
        fig_cm.update_layout(
            height=350, plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#e0e0e0'),
        )
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("Available after model training.")
        st.dataframe(pd.DataFrame(
            {'Not Churned': [0, 0], 'Churned': [0, 0]},
            index=['Not Churned', 'Churned']
        ))

with col_hist:
    st.subheader("📊 Churn Distribution")
    if has_predictions:
        fig_hist = px.histogram(
            gold, x='churn_probability',
            color_discrete_sequence=['#4f8ef7'], nbins=30,
            title='Churn Probability Distribution',
            labels={'churn_probability': 'Churn Probability'},
        )
        fig_hist.add_vline(x=0.5, line_dash='dash', line_color='#ff4b4b',
                           annotation_text='Threshold 0.5')
    else:
        churn_counts = silver['Churn'].value_counts().reset_index()
        churn_counts.columns = ['Churn', 'Count']
        churn_counts['Label'] = churn_counts['Churn'].map({0: 'Retained', 1: 'Churned'})
        fig_hist = px.bar(
            churn_counts, x='Label', y='Count',
            color='Label', color_discrete_map={'Retained': '#2ecc71', 'Churned': '#e74c3c'},
            title='Actual Churn (ground truth)',
        )
        fig_hist.update_layout(showlegend=False)

    fig_hist.update_layout(
        height=350, plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#e0e0e0'),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# ── Section 5: Segment Analysis ───────────────────────────────────────────────
st.subheader("📦 Churn Rate by TenureGroup × MaritalStatus")

if 'TenureGroup' in silver.columns and 'MaritalStatus' in silver.columns:
    seg = (
        silver.groupby(['TenureGroup', 'MaritalStatus'])['Churn']
        .mean().mul(100).round(2).reset_index()
    )
    seg.columns = ['TenureGroup', 'MaritalStatus', 'ChurnRate']

    tenure_order = ['0-3m', '3-6m', '6-12m', '1-2yr', '2yr+']
    seg['TenureGroup'] = pd.Categorical(seg['TenureGroup'],
                                        categories=tenure_order, ordered=True)
    seg = seg.sort_values('TenureGroup')

    fig_seg = px.bar(
        seg, x='TenureGroup', y='ChurnRate', color='MaritalStatus', barmode='group',
        title='Churn Rate (%) by Tenure Group and Marital Status',
        labels={'ChurnRate': 'Churn Rate %', 'TenureGroup': 'Tenure Group'},
        color_discrete_sequence=px.colors.qualitative.Set2, text='ChurnRate',
    )
    fig_seg.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig_seg.update_layout(
        height=420, plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#e0e0e0'),
        legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    st.plotly_chart(fig_seg, use_container_width=True)
else:
    st.warning("TenureGroup or MaritalStatus not found. Run `run_etl()` first.")
