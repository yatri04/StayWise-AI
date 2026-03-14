"""
Data Quality Dashboard Widgets for StayWise.
All widgets accept a DataQualityReport dataclass instance.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Any


# ── DataQualityReport Dataclass ───────────────────────────────────────────────

@dataclass
class DataQualityReport:
    """Structured DQ report object passed to all widget functions."""
    rows: int = 0
    columns: List[str] = field(default_factory=list)
    missing_counts: Dict[str, int] = field(default_factory=dict)     # col → null count
    outlier_pcts: Dict[str, float] = field(default_factory=dict)     # col → outlier %
    rules: List[Dict[str, Any]] = field(default_factory=list)        # [{name, passed, detail}]
    dtype_summary: Dict[str, str] = field(default_factory=dict)      # col → dtype string
    stats: Dict[str, Any] = field(default_factory=dict)              # col → {min,max,mean,std}
    churn_rate_pct: float = 0.0
    dq_failures: Dict[str, str] = field(default_factory=dict)


def build_report_from_df(df: pd.DataFrame, dq_dict: dict = None) -> DataQualityReport:
    """Helper: produce a DataQualityReport from a raw DataFrame + run_dq_rules() output."""
    from src.pipeline.profile import run_dq_rules

    dq_dict   = dq_dict or run_dq_rules(df)
    missing   = df.isnull().sum()
    numerics  = df.select_dtypes('number')

    # Simple 1.5×IQR outlier detection per numeric column
    outlier_pcts = {}
    for col in numerics.columns:
        q1, q3 = numerics[col].quantile(0.25), numerics[col].quantile(0.75)
        iqr = q3 - q1
        mask = (numerics[col] < q1 - 1.5 * iqr) | (numerics[col] > q3 + 1.5 * iqr)
        outlier_pcts[col] = round(mask.mean() * 100, 2)

    # Inline DQ rules list
    critical_cols = ['CustomerID', 'Churn', 'Tenure', 'SatisfactionScore']
    rules = []
    for col in critical_cols:
        null_count = int(df[col].isnull().sum()) if col in df.columns else -1
        rules.append({
            'rule': f'{col} — no nulls',
            'passed': null_count == 0,
            'detail': f'{null_count} nulls' if null_count > 0 else 'OK'
        })
    rules.append({
        'rule': 'row count >= 5630',
        'passed': len(df) >= 5630,
        'detail': f'{len(df):,} rows'
    })

    col_stats = {}
    for col in numerics.columns:
        col_stats[col] = {
            'min':  round(numerics[col].min(), 2),
            'max':  round(numerics[col].max(), 2),
            'mean': round(numerics[col].mean(), 2),
            'std':  round(numerics[col].std(), 2),
        }

    return DataQualityReport(
        rows=len(df),
        columns=list(df.columns),
        missing_counts=missing[missing > 0].to_dict(),
        outlier_pcts=outlier_pcts,
        rules=rules,
        dtype_summary=df.dtypes.astype(str).to_dict(),
        stats=col_stats,
        churn_rate_pct=round(df['Churn'].mean() * 100, 2) if 'Churn' in df.columns else 0.0,
        dq_failures=dq_dict.get('failures', {})
    )


# ── 1. DQ Score Card ──────────────────────────────────────────────────────────

def dq_score_card(report: DataQualityReport) -> None:
    """Renders colored metric cards: total rows, completeness %, and rules pass rate."""
    total_cells   = report.rows * max(len(report.columns), 1)
    missing_total = sum(report.missing_counts.values())
    completeness  = round((1 - missing_total / total_cells) * 100, 2) if total_cells else 100.0
    rules_passed  = sum(1 for r in report.rules if r['passed'])
    rules_total   = len(report.rules)
    pass_rate     = round(rules_passed / rules_total * 100, 1) if rules_total else 100.0

    st.subheader("📊 Data Quality Summary")
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Rows", f"{report.rows:,}")
    with c2:
        color = "normal" if completeness >= 95 else "inverse"
        st.metric("Completeness", f"{completeness}%",
                  delta=f"{completeness - 100:.1f}%", delta_color=color)
    with c3:
        color = "normal" if pass_rate == 100 else "inverse"
        st.metric("Rules Pass Rate", f"{pass_rate}%",
                  delta=f"{rules_passed}/{rules_total} passed", delta_color=color)
    with c4:
        st.metric("Churn Rate", f"{report.churn_rate_pct}%")


# ── 2. Null Heatmap ───────────────────────────────────────────────────────────

def null_heatmap(report: DataQualityReport) -> None:
    """Renders a Plotly heatmap showing null counts per column."""
    st.subheader("🔥 Missing Values Heatmap")
    if not report.missing_counts:
        st.success("✅ No missing values found in any column!")
        return

    cols   = list(report.missing_counts.keys())
    counts = [report.missing_counts[c] for c in cols]
    pcts   = [round(c / report.rows * 100, 2) for c in counts]

    fig = go.Figure(go.Bar(
        x=pcts,
        y=cols,
        orientation='h',
        marker=dict(
            color=pcts,
            colorscale='RdYlGn_r',
            showscale=True,
            colorbar=dict(title='Missing %')
        ),
        text=[f"{p}% ({c} rows)" for p, c in zip(pcts, counts)],
        textposition='outside',
    ))
    fig.update_layout(
        title="Missing Value % by Column",
        xaxis_title="Missing %",
        yaxis_title="Column",
        height=max(300, len(cols) * 35),
        margin=dict(l=200, r=60, t=50, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── 3. Outlier Chart ──────────────────────────────────────────────────────────

def outlier_chart(report: DataQualityReport) -> None:
    """Renders a horizontal bar chart of outlier % per numeric column."""
    st.subheader("📉 Outlier Detection (IQR Method)")
    if not report.outlier_pcts:
        st.info("No numeric columns available for outlier analysis.")
        return

    df_out = pd.DataFrame({
        'column': list(report.outlier_pcts.keys()),
        'outlier_pct': list(report.outlier_pcts.values())
    }).sort_values('outlier_pct', ascending=True)

    fig = px.bar(
        df_out, x='outlier_pct', y='column', orientation='h',
        title='Outlier % per Numeric Column (1.5×IQR)',
        labels={'outlier_pct': 'Outlier %', 'column': 'Column'},
        color='outlier_pct',
        color_continuous_scale='RdYlGn_r',
        text='outlier_pct',
    )
    fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
    fig.update_layout(
        height=max(300, len(df_out) * 35),
        margin=dict(l=180, r=60, t=50, b=40),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0'),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ── 4. Rules Table ────────────────────────────────────────────────────────────

def rules_table(report: DataQualityReport) -> None:
    """Renders a styled DataFrame with green/red rows for pass/fail DQ rules."""
    st.subheader("✅ DQ Rules Validation")
    if not report.rules:
        st.info("No DQ rules configured.")
        return

    df_rules = pd.DataFrame(report.rules)
    df_rules['status'] = df_rules['passed'].map({True: '✅ PASS', False: '❌ FAIL'})
    df_rules = df_rules[['rule', 'status', 'detail']]
    df_rules.columns = ['Rule', 'Status', 'Detail']

    def row_color(row):
        color = '#1a3a1a' if 'PASS' in row['Status'] else '#3a1a1a'
        return [f'background-color: {color}'] * len(row)

    styled = df_rules.style.apply(row_color, axis=1)
    st.dataframe(styled, use_container_width=True, hide_index=True)


# ── 5. Column Profile Expander ────────────────────────────────────────────────

def column_profile_expander(report: DataQualityReport) -> None:
    """Renders one st.expander per column showing dtype and descriptive stats."""
    st.subheader("🔍 Column Profiles")
    if not report.columns:
        st.info("No columns to profile.")
        return

    for col in report.columns:
        dtype  = report.dtype_summary.get(col, 'unknown')
        nulls  = report.missing_counts.get(col, 0)
        with st.expander(f"**{col}** — `{dtype}`  |  {nulls} nulls"):
            meta_col, stat_col = st.columns(2)
            with meta_col:
                st.markdown(f"**dtype:** `{dtype}`")
                st.markdown(f"**nulls:** {nulls} / {report.rows}")
                null_pct = round(nulls / report.rows * 100, 2) if report.rows else 0
                st.progress(max(0.0, 1 - null_pct / 100), text=f"{100 - null_pct:.1f}% complete")

            with stat_col:
                if col in report.stats:
                    s = report.stats[col]
                    st.metric("Min",  s['min'])
                    st.metric("Max",  s['max'])
                    st.metric("Mean", s['mean'])
                    st.metric("Std",  s['std'])
                else:
                    st.markdown("_Categorical column — no numeric stats_")
