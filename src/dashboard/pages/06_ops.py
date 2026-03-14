"""
Ops Page — StayWise Dashboard.
Persona-driven KPIs + high-risk customers, complaint trends, recency buckets, and CSV exports.
"""
import streamlit as st
import plotly.express as px
import pandas as pd
from src.warehouse.sqlite_client import query
from src.dashboard.components.kpi_renderer import render_kpi_cards

st.set_page_config(page_title="Ops View", layout="wide")
st.title("⚙️ Operations — High-Risk Customer Actions")
st.caption("Persona-driven KPIs, at-risk identification, and targeted retention strategies.")

# ── Persona KPI Cards ─────────────────────────────────────────────────────────
st.subheader("🚨 Operations KPIs")
render_kpi_cards('operations')

st.divider()

# ── Data loaders ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=60)
def load_high_risk():
    try:
        df = query("""
            SELECT CustomerID, churn_probability, risk_segment, Tenure,
                   SatisfactionScore, Complain, DaySinceLastOrder,
                   PreferredPaymentMode, MaritalStatus, cluster_id
            FROM semantic_high_risk_actions
            LIMIT 50
        """)
        if len(df) == 0:
            raise ValueError("View empty — fallback")
        return df
    except Exception:
        return query("""
            SELECT CustomerID, Tenure, SatisfactionScore, Complain,
                   DaySinceLastOrder, PreferredPaymentMode, MaritalStatus
            FROM silver_customers WHERE Churn = 1
            ORDER BY DaySinceLastOrder DESC LIMIT 50
        """)

@st.cache_data(ttl=300)
def load_silver():
    return query("SELECT * FROM silver_customers")

try:
    high_risk = load_high_risk()
    silver    = load_silver()
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

# ── Section 1: High-Risk Customer Table + Strategy ────────────────────────────
st.subheader("🔴 Top 50 High-Risk Customers")
col_table, col_action = st.columns([3, 1])

with col_table:
    if high_risk.empty:
        st.info("No high-risk customers found. Run `run_etl()` first.")
    else:
        display_df = high_risk.copy()
        if 'churn_probability' in display_df.columns:
            display_df['churn_probability'] = pd.to_numeric(display_df['churn_probability'], errors='coerce')
            display_df['Risk %'] = (display_df['churn_probability'] * 100).round(1)

        def color_risk(val):
            if isinstance(val, float):
                if val >= 70:  return 'background-color: #3a1010; color: #ff4b4b'
                elif val >= 50: return 'background-color: #3a2a10; color: #f39c12'
                return 'background-color: #102a10; color: #2ecc71'
            return ''

        styled = display_df.style
        if 'Risk %' in display_df.columns:
            styled = styled.map(color_risk, subset=['Risk %'])
        st.dataframe(styled, use_container_width=True, hide_index=True,
                     height=min(600, len(display_df) * 37 + 40))

with col_action:
    st.markdown("### ⚡ Retention Strategy")
    selected_id = st.selectbox(
        "Select CustomerID",
        options=high_risk['CustomerID'].tolist() if not high_risk.empty else [],
        key="ops_customer_select"
    )

    if st.button("🎯 Generate Strategy", type="primary", use_container_width=True):
        if selected_id:
            row = high_risk[high_risk['CustomerID'] == selected_id].iloc[0]
            st.success(f"Strategy for **{selected_id}**")
            strategies = []
            if row.get('SatisfactionScore', 5) <= 2:
                strategies.append("📞 Escalate to Customer Success team")
            if row.get('Complain', 0) == 1:
                strategies.append("🎁 Offer resolution voucher (₹200)")
            if row.get('DaySinceLastOrder', 0) >= 15:
                strategies.append("📧 Re-engagement email — 20% discount")
            if row.get('Tenure', 99) <= 6:
                strategies.append("🤝 Assign dedicated onboarding manager")
            if not strategies:
                strategies.append("🔔 Add to weekly churn watch list")
            for s in strategies:
                st.markdown(f"- {s}")

    st.divider()
    st.markdown("### 📥 Export")
    csv_top50 = high_risk.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="⬇️ Download Top 50 CSV",
        data=csv_top50,
        file_name="high_risk_customers.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.divider()

# ── Section 2: Complaint Trend + Recency Buckets ─────────────────────────────
col_complaint, col_recency = st.columns(2)

with col_complaint:
    st.subheader("📣 Complaint Rate by City Tier")
    if 'CityTier' in silver.columns and 'Complain' in silver.columns:
        comp_df = (
            silver.groupby('CityTier')
            .agg(complaint_rate=('Complain', 'mean'), customer_count=('CustomerID', 'count'))
            .reset_index()
        )
        comp_df['complaint_rate'] = (comp_df['complaint_rate'] * 100).round(2)
        comp_df['CityTier'] = comp_df['CityTier'].map(
            {1: 'Tier-1 Metro', 2: 'Tier-2 City', 3: 'Tier-3 Town'}
        ).fillna(comp_df['CityTier'].astype(str))

        fig_comp = px.bar(
            comp_df, x='CityTier', y='complaint_rate',
            color='CityTier', title='Complaint Rate (%) by City Tier',
            labels={'complaint_rate': 'Complaint Rate %'},
            color_discrete_sequence=['#e74c3c', '#f39c12', '#3498db'],
            text='complaint_rate',
        )
        fig_comp.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_comp.update_layout(
            height=370, showlegend=False,
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0'),
        )
        st.plotly_chart(fig_comp, use_container_width=True)
    else:
        st.info("CityTier / Complain not found in silver_customers.")

with col_recency:
    st.subheader("⏱️ Customers by Days Since Last Order")
    if 'DaySinceLastOrder' in silver.columns:
        def recency_bucket(d):
            if d <= 7:    return '0-7 days'
            elif d <= 14: return '8-14 days'
            elif d <= 30: return '15-30 days'
            else:          return '30+ days'

        rec_df = silver.copy()
        rec_df['Recency'] = rec_df['DaySinceLastOrder'].apply(recency_bucket)
        bucket_summary = (
            rec_df.groupby('Recency')
            .agg(customers=('CustomerID', 'count'), churn_rate=('Churn', 'mean'))
            .reset_index()
        )
        bucket_summary['churn_rate'] = (bucket_summary['churn_rate'] * 100).round(1)
        bucket_order = ['0-7 days', '8-14 days', '15-30 days', '30+ days']
        bucket_summary['Recency'] = pd.Categorical(
            bucket_summary['Recency'], categories=bucket_order, ordered=True
        )
        bucket_summary = bucket_summary.sort_values('Recency')

        fig_rec = px.bar(
            bucket_summary, x='Recency', y='customers',
            color='churn_rate', color_continuous_scale='RdYlGn_r',
            title='Customer Count by Recency Bucket (colored by Churn %)',
            labels={'customers': 'Customers', 'Recency': 'Recency Bucket', 'churn_rate': 'Churn %'},
            text='customers',
        )
        fig_rec.update_traces(textposition='outside')
        fig_rec.update_layout(
            height=370,
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#e0e0e0'),
            coloraxis_colorbar=dict(title='Churn %'),
        )
        st.plotly_chart(fig_rec, use_container_width=True)
    else:
        st.info("DaySinceLastOrder not found in silver_customers.")

st.divider()

# ── Section 3: Full At-Risk Export ────────────────────────────────────────────
st.subheader("📤 Export All Churned Customers")
full_cols = ['CustomerID', 'Tenure', 'SatisfactionScore', 'Complain',
             'DaySinceLastOrder', 'CashbackAmount', 'Churn', 'TenureGroup',
             'EngagementScore', 'IsLapsing']
avail    = [c for c in full_cols if c in silver.columns]
at_risk  = silver[silver['Churn'] == 1][avail]
csv_full = at_risk.to_csv(index=False).encode('utf-8')
st.download_button(
    label=f"⬇️ Download All {len(at_risk):,} Churned Customers",
    data=csv_full,
    file_name="all_churned_customers.csv",
    mime="text/csv",
)
