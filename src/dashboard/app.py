import streamlit as st

# 1. Page Config
st.set_page_config(
    layout="wide",
    page_title="StayWise Churn Intelligence",
    page_icon="🔮",
    initial_sidebar_state="expanded"
)

# 2. Design System CSS
v3_styles = """
<style>
/* CSS Variables */
:root {
  --bg0: #080c14;
  --bg1: #0d1321;
  --bg2: #111c30;
  --bg3: #162035;
  --card: #131d35;
  --card2: #1a2744;
  --card3: #1e2e4a;
  --c1: #00d4ff;
  --c2: #7c3aed;
  --c3: #10b981;
  --c4: #f59e0b;
  --c5: #ef4444;
  --t1: #f0f4ff;
  --t2: #8892b0;
  --t3: #4a5568;
  --t4: #2a3550;
  --bd: rgba(0,212,255,0.10);
  --bd2: rgba(0,212,255,0.20);
  --r: 10px;
  --r2: 14px;
}

/* Global Typography */
body {
  font-family: system-ui, -apple-system, sans-serif;
  color: var(--t1);
  font-size: 13px;
}
h1, h2, h3, h4, h5, h6 {
  font-weight: 500;
}
b, strong {
  font-weight: 700;
}

/* Global Rules */
.stApp {
  background-color: var(--bg0);
}
#MainMenu, footer, header {
  display: none !important;
}
.block-container {
  padding-top: 1rem !important;
}

/* Plotly Defaults override (some handled in Python, some here if possible) */

/* KPI Card */
.kpi {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: var(--r);
  padding: 13px 12px;
  position: relative;
  overflow: hidden;
}
.kpi::after {
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: var(--kc, var(--c1));
}
.kpi .kpi-label {
  font-size: 10px;
  color: var(--t3);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.kpi .kpi-val {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.03em;
  margin-top: 4px;
}
.kpi .kpi-diff {
  font-size: 10px;
  color: var(--c3); /* default */
  margin-top: 4px;
}
.kpi .kpi-icon {
  position: absolute;
  top: 12px;
  right: 12px;
  opacity: 0.35;
  font-size: 16px;
}

/* Regular Card */
.card {
  background: var(--card);
  border: 1px solid var(--bd);
  border-radius: var(--r2);
  padding: 14px;
  margin-bottom: 1rem;
}
.card-header {
  display: flex;
  flex-direction: row;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}
.card-title {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--t2);
  letter-spacing: 0.04em;
  text-transform: uppercase;
}
.card-title-pill {
  font-size: 9.5px;
  padding: 2px 8px;
  background: rgba(0,212,255, 0.1);
  color: var(--c1);
  border-radius: 10px;
  text-transform: none;
}

/* Sidebar / Navigation */
.sidebar-wrapper {
  /* Note: true sidebar injection requires hacky nth-child DOM overrides in Streamlit, 
     but we can apply these classes to custom HTML inside the sidebar. */
  width: 212px;
  background: var(--bg1);
  border-right: 1px solid var(--bd);
  height: 100vh;
}
.nav-group {
  font-size: 10px;
  color: var(--t4);
  letter-spacing: 0.08em;
  padding: 10px 14px 4px;
  text-transform: uppercase;
}
.nav-item {
  font-size: 12.5px;
  padding: 7px 14px;
  border-left: 2px solid transparent;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: space-between;
  text-decoration: none;
  color: var(--t2);
}
.nav-item:hover {
  color: var(--t2);
  background: rgba(255,255,255,0.03);
  border-left: 2px solid rgba(0,212,255,0.25);
}
.nav-item.active {
  color: var(--t1);
  background: rgba(0,212,255,0.07);
  border-left: 2px solid var(--c1);
}
.nav-expand.open {
  background: rgba(0,212,255,0.05);
  border-left: 2px solid rgba(0,212,255,0.4);
}
.nav-sub {
  padding-left: 37px;
  font-size: 11.5px;
  padding-top: 6px;
  padding-bottom: 6px;
  display: block;
  color: var(--t2);
  text-decoration: none;
  border-left: 2px solid transparent;
}
.nav-sub:hover {
  color: var(--t2);
  border-left: 2px solid rgba(0,212,255,0.15);
}
.nav-sub.active {
  color: var(--c1);
  border-left: 2px solid var(--c1);
}
.nav-children {
  max-height: 0;
  overflow: hidden;
  transition: max-height 0.25s ease;
}
.nav-children.open {
  max-height: 200px;
}

/* Topbar */
.topbar {
  height: 44px;
  background: var(--bg1);
  border-bottom: 1px solid var(--bd);
  display: flex;
  align-items: center;
  padding: 0 20px;
}
.breadcrumb {
  font-size: 11.5px;
  color: var(--t3);
  display: flex;
  align-items: center;
  gap: 6px;
}
.breadcrumb-active {
  color: var(--t1);
  font-weight: 700;
}
.breadcrumb-separator {
  color: var(--t4);
}
.topbar-right {
  margin-left: auto;
  display: flex;
  align-items: center;
  gap: 12px;
}

/* Live Streaming Badge */
.live-badge {
  display: flex;
  align-items: center;
  gap: 4px;
  padding: 3px 9px;
  background: rgba(16,185,129,0.1);
  border: 1px solid rgba(16,185,129,0.22);
  border-radius: 20px;
  font-size: 10px;
  font-weight: 700;
  color: var(--c3);
}
.pulse-dot {
  width: 6px;
  height: 6px;
  background: var(--c3);
  border-radius: 50%;
  animation: pulse 2s ease-in-out infinite;
}
@keyframes pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.3; transform: scale(0.7); }
}

/* Buttons */
.btn-prim {
  background: linear-gradient(135deg, var(--c1), var(--c2));
  border: none;
  border-radius: var(--r);
  padding: 6px 13px;
  color: white;
  font-size: 11.5px;
  cursor: pointer;
}
.btn-sec {
  background: rgba(255,255,255,0.04);
  border: 1px solid var(--bd);
  color: var(--t2);
  font-size: 11.5px;
  border-radius: var(--r);
  padding: 6px 13px;
  cursor: pointer;
}
.btn-sec:hover {
  background: rgba(255,255,255,0.07);
  color: var(--t1);
}

/* Tables */
.dt {
  width: 100%;
  font-size: 11.5px;
  border-collapse: collapse;
}
.dt th {
  font-size: 10px;
  color: var(--t3);
  text-transform: uppercase;
  letter-spacing: 0.06em;
  border-bottom: 1px solid var(--bd);
  text-align: left;
  padding-bottom: 6px;
}
.dt td {
  padding: 7px 8px;
  border-bottom: 1px solid rgba(255,255,255,0.03);
}
.dt tr:hover {
  background: rgba(0,212,255,0.03);
  color: var(--t1);
}

/* Pills */
.pill {
  display: inline-block;
  border-radius: 12px;
  font-size: 10px;
  font-weight: 600;
  padding: 2px 8px;
}
.pill-r { background: rgba(239,68,68,0.12); color: #ef4444; border: 1px solid rgba(239,68,68,0.25); }
.pill-a { background: rgba(245,158,11,0.12); color: #f59e0b; border: 1px solid rgba(245,158,11,0.25); }
.pill-g { background: rgba(16,185,129,0.12); color: #10b981; border: 1px solid rgba(16,185,129,0.25); }

/* Segment Bars */
.seg-container {
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.seg-row {
  display: flex;
  flex-direction: row;
  align-items: center;
  gap: 7px;
}
.seg-label {
  width: 70px;
  text-align: right;
  font-size: 11px;
  color: var(--t2);
}
.seg-track {
  flex: 1;
  background: var(--bg3);
  border-radius: 4px;
  height: 5px; /* Default height */
  position: relative;
  overflow: hidden;
}
.seg-fill {
  position: absolute;
  top: 0; left: 0; bottom: 0;
  border-radius: 4px;
}
.seg-value {
  width: 32px;
  text-align: right;
  font-size: 11px;
  color: var(--t1);
}

/* Feature Importance Bars */
.feat-row .seg-label { width: 82px; }
.feat-row .seg-track { height: 8px; }
.feat-row .seg-fill { background: linear-gradient(90deg, rgba(0,212,255,0.4), rgba(0,212,255,0.85)); }

/* Live Stream Card */
.stream-card {
  background: rgba(16,185,129,0.07);
  border: 1px solid rgba(16,185,129,0.18);
  border-radius: var(--r);
  padding: 9px 11px;
}

/* Signal Cards */
.signal-card {
  display: flex;
  flex-direction: row;
  align-items: flex-start;
  gap: 9px;
  padding: 8px 10px;
  border-radius: var(--r);
  background: var(--card2);
  border-left: 3px solid transparent; /* Set via inline styles based on signal type */
  margin-bottom: 6px;
}
.signal-badge {
  font-size: 9.5px;
  font-weight: 700;
  text-transform: uppercase;
}
.signal-msg {
  font-size: 11px;
  color: var(--t2);
}

/* Retention Tier Blocks */
.tier-block {
  border-radius: var(--r);
  border-left: 3px solid var(--bd);
  padding: 10px 12px;
  margin-bottom: 6px;
  background: var(--card2);
}
.tier-label {
  font-size: 9.5px;
  font-weight: 700;
  text-transform: uppercase;
  margin-bottom: 4px;
  color: var(--t1);
}
.tier-text {
  font-size: 11.5px;
  color: var(--t2);
}

</style>
"""

st.markdown(v3_styles, unsafe_allow_html=True)

# 3. Placeholder Content
st.title("Loading...")
st.write("Initializing StayWise v3 Dashboard Router components...")

