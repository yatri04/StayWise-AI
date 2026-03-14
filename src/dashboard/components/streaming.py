import streamlit as st
from streamlit_autorefresh import st_autorefresh
from config.settings import REFRESH_INTERVAL_MS
from src.simulation.data_generator import start_background_scheduler, get_stream_stats

def fetch_stream_stats():
    return get_stream_stats()

def render_streaming_status():
    st_autorefresh(interval=REFRESH_INTERVAL_MS, key="data_streaming_refresh")
    
    st.sidebar.header("Streaming Control")
    if 'scheduler_active' not in st.session_state:
        st.session_state.scheduler_active = False

    enable_stream = st.sidebar.toggle("Enable Live Streaming", value=st.session_state.scheduler_active)
    
    if enable_stream and not st.session_state.scheduler_active:
        start_background_scheduler(block=False, run_immediate=False)
        st.session_state.scheduler_active = True
        
    if not enable_stream and st.session_state.scheduler_active:
        st.session_state.scheduler_active = False
        
    if st.session_state.scheduler_active:
        st.sidebar.success("Real-time data stream active")
        
    st.subheader("Live Stream Metrics")
    rows, last_time = fetch_stream_stats()
    col1, col2 = st.columns(2)
    col1.metric("Total Streamed Events", rows)
    if last_time and last_time != "N/A":
        col2.metric("Last Batch Time", last_time)
    st.markdown("---")
