"""
Shared KPI renderer for StayWise persona dashboards.
Executes SQL KPIs from PERSONAS config and renders metric cards.
"""
import streamlit as st
from src.warehouse.sqlite_client import query as db_query

def render_kpi_cards(persona_key: str) -> dict:
    """
    Renders metric cards for all KPIs in the given persona.
    Returns dict of {kpi_id: value}.
    """
    from config.personas import PERSONAS
    persona = PERSONAS.get(persona_key, {})
    kpis    = persona.get('kpis', [])

    if not kpis:
        return {}

    values = {}
    cols_needed = [k for k in kpis if k.get('sql')]  # only ones with SQL
    cols = st.columns(len(kpis))

    for i, kpi in enumerate(kpis):
        kpi_id  = kpi['id']
        label   = kpi['label']
        fmt     = kpi.get('format', 'count')
        target  = kpi.get('target')
        direction = kpi.get('direction', 'higher_better')
        sql     = kpi.get('sql')

        # Fetch value
        value = None
        if sql:
            try:
                result = db_query(sql)
                raw = result.iloc[0, 0]
                value = float(raw) if raw is not None else None
            except Exception as e:
                value = None

        values[kpi_id] = value

        # Format display string
        if value is None:
            display = "—"
            delta_str = None
            delta_color = "off"
        else:
            if fmt == '%':
                display = f"{value:.1f}%"
            elif fmt == 'score':
                display = f"{value:.4f}" if value < 10 else f"{value:.2f}"
            elif fmt == 'days':
                display = f"{value:.1f} days"
            else:
                display = f"{int(value):,}"

            # Delta vs target
            if target is not None:
                diff = value - target
                if fmt == '%':
                    delta_str = f"{diff:+.1f}% vs target"
                elif fmt == 'count':
                    delta_str = f"{int(diff):+,} vs target"
                else:
                    delta_str = f"{diff:+.2f} vs target"

                if direction == 'lower_better':
                    delta_color = "inverse" if diff > 0 else "normal"
                else:
                    delta_color = "normal" if diff > 0 else "inverse"
            else:
                delta_str = None
                delta_color = "off"

        with cols[i]:
            st.metric(label=label, value=display,
                      delta=delta_str, delta_color=delta_color)

    return values
