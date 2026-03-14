"""
Overview page for StayWise dashboard.
Shows live streaming status, DQ report, and key warehouse stats.
"""
import streamlit as st
from streamlit_autorefresh import st_autorefresh
from src.dashboard.components.streaming import render_streaming_status
from src.dashboard.components.dq_widgets import (
    DataQualityReport, build_report_from_df,
    dq_score_card, null_heatmap, outlier_chart,
    rules_table, column_profile_expander
)
from src.warehouse.sqlite_client import query
from config.settings import APP_TITLE

# ── Page config & auto-refresh ────────────────────────────────────────────────
st.set_page_config(page_title=f"{APP_TITLE} — Overview", layout="wide")

# Auto-refresh every 5 minutes (300 000 ms)
st_autorefresh(interval=300_000, key="overview_autorefresh")

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🏠 Overview")
st.caption("Real-time pulse of streamed customer events from the SQLite warehouse.")

# ── Streaming status sidebar widget ──────────────────────────────────────────
render_streaming_status()

st.divider()

# ── Live KPIs from warehouse ──────────────────────────────────────────────────
def load_kpis():
    bronze_count  = query('SELECT COUNT(*) as cnt FROM bronze_raw_customers')['cnt'].iloc[0]
    stream_count  = query('SELECT COUNT(*) as cnt FROM bronze_stream_events')['cnt'].iloc[0]
    silver_count  = query('SELECT COUNT(*) as cnt FROM silver_customers')['cnt'].iloc[0]
    gold_count    = query('SELECT COUNT(*) as cnt FROM gold_fact_customers')['cnt'].iloc[0]
    return bronze_count, stream_count, silver_count, gold_count

try:
    bronze, stream, silver, gold = load_kpis()
    st.subheader("📦 Warehouse Layer Stats")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🥉 Bronze Raw",     f"{bronze:,}")
    c2.metric("📡 Stream Events",  f"{stream:,}")
    c3.metric("🥈 Silver Cleaned", f"{silver:,}")
    c4.metric("🥇 Gold Facts",     f"{gold:,}")
except Exception as e:
    st.warning(f"Could not load warehouse stats: {e}")

st.divider()

# ── DQ Report Section ─────────────────────────────────────────────────────────
st.subheader("🧪 Data Quality Report")

@st.cache_data(ttl=300)
def load_dq_report():
    df = query('SELECT * FROM bronze_raw_customers')
    return build_report_from_df(df)

try:
    report = load_dq_report()
    dq_score_card(report)
    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🔥 Null Heatmap", "📉 Outliers", "✅ Rules", "🔍 Column Profiles"]
    )
    with tab1:
        null_heatmap(report)
    with tab2:
        outlier_chart(report)
    with tab3:
        rules_table(report)
    with tab4:
        column_profile_expander(report)

except Exception as e:
    st.error(f"Could not load DQ report: {e}")
