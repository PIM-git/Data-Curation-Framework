import streamlit as st
from datetime import timedelta
from pipeline import AlarmFaultPipeline_4_metrics
from preprocessing import Preprocessor
from evaluation import entropy_reduction
from filters import precision_recall_filter, filter_duration, apply_filtering_on_messages, remove_messages
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent 
PROJECT_DIR = APP_DIR.parent                      

sys.path.insert(0, str(PROJECT_DIR / "structured_code"))
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(APP_DIR))


st.set_page_config(
    page_title="Filtering",
    layout="wide"
)

st.title("🔍 Filtering Options")
st.caption(
    "Apply one or more filtering techniques to refine alarm data. "
 
 "Filters are applied sequentially in the predefined order."
)


# ------------------------------------------------------------------
# Safety check
# ------------------------------------------------------------------
if "alarms_df" not in st.session_state or "states_df" not in st.session_state:
    st.warning("No data found. Please upload files on the main page first.")
    if st.button("⬅ Back to main"):
        st.switch_page("app.py")
    st.stop()

# ------------------------------------------------------------------
# Cached computations (only rerun when the inputs change)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=True)
def preprocess_data(raw_alarms_df, raw_states_df):
    alarms_df, states_df = Preprocessor.parse_timestamps(raw_alarms_df, raw_states_df)
    alarm_file = Preprocessor.add_alarm_type(alarms_df)
    state_file = Preprocessor.productivity_states(states_df)
    alarm_file = Preprocessor.assign_states(alarm_file, state_file)
    return alarms_df, states_df, alarm_file, state_file


@st.cache_data(show_spinner="Computing precision and recall…")
def compute_metrics(alarm_file, states_df, window_minutes):
    # previously recomputed on every click on the page
    return AlarmFaultPipeline_4_metrics(window_minutes=window_minutes, min_support=0.05, min_confidence=0.5).run(alarm_file, states_df)

alarms_df, states_df, alarm_file, state_file = preprocess_data(st.session_state["alarms_df"], st.session_state["states_df"])


# ------------------------------------------------------------------
# Filtering UI
# ------------------------------------------------------------------
methods = [
    "Filter based on alarm messages",
    "Filter based on alarm duration",
    "Filter based on precision and recall"
]

if "filter_reset_id" not in st.session_state:
    st.session_state["filter_reset_id"] = 0

selected_methods = st.multiselect(
    "Select filtering techniques:",
    options=methods,
    key=f"selected_filters_{st.session_state['filter_reset_id']}"
)


if st.button("🔄 Reset all filters"):
    st.session_state["filtered_df"] = alarm_file.copy()
    st.session_state["messages_filtered_df"] = None
    st.session_state["filter_applied"] = False

    # Create a new widget
    st.session_state["filter_reset_id"] += 1

    st.rerun()


summary_metrics = None

if "messages_filtered_df" not in st.session_state:
    st.session_state["messages_filtered_df"] = None

if "filtered_df" not in st.session_state:
    st.session_state["filtered_df"] = alarm_file.copy()

if "filter_applied" not in st.session_state:
    st.session_state["filter_applied"] = False


if selected_methods:
    if "Filter based on alarm messages" in selected_methods:
        st.markdown("### Available Alarms and Messages")
        messages_to_remove = remove_messages(original_alarms=alarms_df)
        run_filter = st.button("Extract the selected alarms")
        if messages_to_remove is not None and run_filter:
            st.session_state["filtered_df"] = apply_filtering_on_messages(preprocessed_alarms_df=alarm_file, alarm_selected=messages_to_remove)
            st.session_state["messages_filtered_df"] = st.session_state["filtered_df"]
            st.session_state["filter_applied"] = True
            st.write(f"The filtered file contains {len(st.session_state['filtered_df'])} rows.")
            if st.session_state["messages_filtered_df"] is not None:
                with st.expander("Show filtered file", expanded=False):
                    st.dataframe(st.session_state["messages_filtered_df"])
                    csv_data = st.session_state["messages_filtered_df"].to_csv(index=False).encode("utf-8")
                    st.download_button(label="Download filtered data (messages)", data=csv_data, file_name="filtered_messages.csv", mime="text/csv")

    if "Filter based on alarm duration" in selected_methods:
        duration = st.number_input("Enter duration (seconds)", min_value=0.0, max_value=4200000.0, format="%.f")
        with st.form("Duration filter"):
            apply_message = st.form_submit_button("Apply duration filter")
        if apply_message:
            set_duration = timedelta(seconds=duration)
            st.session_state["filtered_df"], stats = filter_duration(
                    df=st.session_state["filtered_df"],
                    duration_alarms=set_duration
                )
            st.write(len(st.session_state["filtered_df"]))
            st.session_state["filter_applied"] = True
            with st.expander("Show filtered file", expanded=False):
                st.write(stats)
                st.dataframe(st.session_state["filtered_df"])
                csv_data = st.session_state["filtered_df"].to_csv(index=False).encode("utf-8")
                st.download_button(label="Download filtered data (duration)", data=csv_data, file_name="filtered_alarm_duration.csv", mime="text/csv")

    if "Filter based on precision and recall" in selected_methods:
        time_before_unproductive = st.number_input("Enter the minutes before a fault", min_value=0.0, max_value=452.0)
        if time_before_unproductive:
            summary_metrics = compute_metrics(alarm_file, states_df, time_before_unproductive)
        st.write(summary_metrics)
        if summary_metrics is not None:
            # "%.2f" instead of "%.f": with "%.f" a value such as 0.3 was shown as 0
            precision = st.number_input("Enter min. precision", min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
            recall = st.number_input("Enter min. recall", min_value=0.0, max_value=1.0, step=0.01, format="%.2f")
            with st.form("Precision&Recall filter"):
                pr_message = st.form_submit_button("Apply precision & recall filter")
            if pr_message:
                st.session_state["filtered_df"] = precision_recall_filter(metrics_df=summary_metrics, alarms_df=st.session_state["filtered_df"], precision_value=precision, recall_value=recall)
                st.session_state["filter_applied"] = True
                st.write(len(st.session_state["filtered_df"]))
                with st.expander("Show filtered file", expanded=False):
                    st.dataframe(st.session_state["filtered_df"])
                    csv_data = st.session_state["filtered_df"].to_csv(index=False).encode("utf-8")
                    st.download_button(label="Download filtered data (precision & recall)", data=csv_data, file_name="filtered_precision&recall.csv", mime="text/csv")
        else:
            st.info("Enter the minutes before a fault to compute precision and recall.")

    if st.session_state["filter_applied"] and st.session_state["filtered_df"] is not None:
        st.success("Filtering complete. Data saved for preprocessing page.")


        st.subheader("📊 Entropy reduction")
        if st.button("Compute entropy and entropy reduction"):

            H_before, H_after, reduction_pct_res = entropy_reduction(alarm_file, st.session_state["filtered_df"], "alarm_type", "alarm_type")
            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Length original file", len(alarm_file))
            c2.metric("Length filtered file", len(st.session_state["filtered_df"]))
            c3.metric("Original entropy", f"{H_before:.4f}")
            c4.metric("Filtered entropy", f"{H_after:.4f}")

            st.metric("Entropy reduction", f"{reduction_pct_res:.2f}%")
else:
    st.warning("Please select a filter")

col1, col2 = st.columns(2)
with col1:
    if st.button("⬅ Back to main"):
        st.switch_page("app.py")
with col2:
    if st.button("⚙️ Preprocessing"):
        st.switch_page("pages/preprocessing.py")