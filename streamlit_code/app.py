import streamlit as st
import pandas as pd
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent        
PROJECT_DIR = APP_DIR.parent                      

sys.path.insert(0, str(PROJECT_DIR / "structured_code")) 
sys.path.insert(0, str(PROJECT_DIR))                      
sys.path.insert(0, str(APP_DIR)) 



st.set_page_config(page_title="Alarms & Machine States Analysis", layout="wide", initial_sidebar_state="collapsed")

st.title("🔧 Alarm & Machine State Analysis Tool")

colA = st.columns(1)[0]

with colA:
    st.header("📁 Upload Files")
    alarms_original = st.file_uploader("Raw alarm file", type=["csv"])
    states_original = st.file_uploader("Raw machine state file", type=["csv"])


if alarms_original is not None and states_original is not None:
    # New files: forget the filtering/preprocessing results of the previous files
    files_id = (alarms_original.name, alarms_original.size, states_original.name, states_original.size)
    if st.session_state.get("files_id") != files_id:
        for key in ["filtered_df", "messages_filtered_df", "filter_applied",
                    "df_processed", "preprocessing_done", "lookback", "df_alarms", "df_states"]:
            st.session_state.pop(key, None)
        st.session_state["files_id"] = files_id

    # Load DataFrames safely
    alarms = pd.read_csv(alarms_original, sep=',', quotechar='"', on_bad_lines='skip')
    states = pd.read_csv(states_original, sep=',', quotechar='"', on_bad_lines='skip')

    st.session_state["alarms_df"] = alarms
    st.session_state["states_df"] = states

# Data stays in session_state when you come back to this page (the upload fields are then empty)
data_loaded = "alarms_df" in st.session_state and "states_df" in st.session_state

if data_loaded:
    alarms = st.session_state["alarms_df"]
    states = st.session_state["states_df"]
    st.info(f"Alarms file shape: **{alarms.shape[0]} rows × {alarms.shape[1]} columns**")
    st.info(f"States file shape: **{states.shape[0]} rows × {states.shape[1]} columns**")
    with st.expander("Show alarms file", expanded=False):
        st.write(alarms)
    with st.expander("Show states file", expanded=False):
        st.write(states)

st.divider()

col1, col2 = st.columns(2)

with col1:
    if st.button("🔍 Filter"):
        if data_loaded:
            st.switch_page("pages/filtering.py")
        elif alarms_original is None and states_original is None:
            st.warning("Both files are missing, please upload them.")
        elif alarms_original is None:
            st.warning("Please upload the alarms file.")
        else:
            st.warning("Please upload the states file.")
with col2:
    if st.button("⚙️ Preprocessing"):
        st.switch_page("pages/preprocessing.py")
