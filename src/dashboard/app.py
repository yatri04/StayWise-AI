import sys
from pathlib import Path

# Provide root path resolution if started deeply
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import streamlit as st
from config.settings import APP_TITLE, PAGE_ICON

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(APP_TITLE)
st.sidebar.info("Select a page from the sidebar to begin.")
st.write("Welcome to the StayWise AI Platform Main Dashboard. Please select a page from the sidebar.")
