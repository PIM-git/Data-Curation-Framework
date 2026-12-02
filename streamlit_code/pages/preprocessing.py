import streamlit as st
from datetime import timedelta
from evaluation import alignment_rate, orphan_ratio
from additional_feat import preprocessing_explanations, toggle_explanation, color_by_group
from eventbased_pre import prepare_alarms_and_states, aggregate_states, eventbased_target_horizon, assign_target_horizon_rowwise, dbn_data_preprocessing2
from preprocessing import Preprocessor
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent  
PROJECT_DIR = APP_DIR.parent                      

sys.path.insert(0, str(PROJECT_DIR / "structured_code"))
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(APP_DIR))



st.title("⚙️ Preprocessing Options")

alarms_raw = st.session_state.get("alarms_df")
states_raw = st.session_state.get("states_df")


if alarms_raw is None or states_raw is None:
    st.warning("No data found. Please upload files on the main page first.")
else:

    alarms, states = Preprocessor.parse_timestamps(alarms_raw, states_raw)

    if "filtered_df" in st.session_state:
        alarm_file = st.session_state["filtered_df"]
    else:
        alarm_file = Preprocessor.add_alarm_type(alarms)



    state_file = Preprocessor.productivity_states(states)
    alarm_file = Preprocessor.assign_states(alarm_file, state_file)
    df_alarms, df_states = prepare_alarms_and_states(alarm_file, state_file)
    if "preprocessing_done" not in st.session_state:
        st.session_state["preprocessing_done"] = False

    if "preprocessing_reset_id" not in st.session_state:
        st.session_state["preprocessing_reset_id"] = 0

    if st.button("🔄 Reset all preprocessing options"):
        st.session_state["df_processed"] = alarm_file.copy()
        st.session_state["preprocessing_done"] = False

        # Reset the selectbox by creating a new widget key
        st.session_state["preprocessing_reset_id"] += 1

        st.rerun()


    st.markdown("### Alarm Preprocessing Options")
    set_preprocessing_method = st.selectbox("Select how you want the data to be preprocessed:", ["Select…", 'Event-Based Preprocessing with Forecast Horizon', "Time-Window Preprocessing with Threshold for Productivity state"], key=f"preprocessing_method_{st.session_state['preprocessing_reset_id']}")
    toggle_explanation(set_preprocessing_method, preprocessing_explanations)


    with st.expander("Hyperparameters", expanded=True):
    # User selects time window

        if set_preprocessing_method == "Time-Window Preprocessing with Threshold for Productivity state":
            time_window_minutes = st.number_input(
            "Enter lookback window (minutes)",
            min_value=0.0,
            max_value=4200000.0,
            value=0.0,
            step=0.1,
            format="%.f"
        )
            horizon_minutes = st.number_input("Enter a horizon (minutes)", min_value=0.0, max_value=42000.0, format="%.f")
            state_threshold_minutes = st.number_input("Enter a desired state duration (minutes)", min_value=0.0, max_value=420.0, format="%.f")

            run_processing = st.button("Run preprocessing")

            if run_processing and time_window_minutes <= 0:
                st.error("The lookback window must be greater than 0 minutes.")
            elif run_processing:
                set_time_window = timedelta(minutes=time_window_minutes)
                set_horizon = timedelta(minutes=horizon_minutes)
                set_future_threshold = timedelta(minutes=state_threshold_minutes)

                st.write("Running preprocessing with percentage target state...")
                df_processed = assign_target_horizon_rowwise(df_alarms, df_states, set_time_window, set_horizon, set_future_threshold)
                st.session_state["df_processed"] = df_processed
                st.session_state["preprocessing_done"] = True
                st.session_state["lookback"] = time_window_minutes  # used by the model page

                csv_data = df_processed.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download preprocessed data",
                    data=csv_data,
                    file_name="preprocessed_target_based_on_percentage.csv",
                    mime="text/csv"
                )



        if set_preprocessing_method == 'Event-Based Preprocessing with Forecast Horizon':
            horizon_minutes = st.number_input("Enter a horizon (minutes)", min_value=0.0, max_value=42000.0, format="%.f")
            state_minutes = st.number_input("Enter a desired state duration (minutes)", min_value=0.0, max_value=420.0, format="%.f")

            run_processing = st.button("Run preprocessing")

            if run_processing:
                set_horizon = timedelta(minutes=horizon_minutes)
                set_state_duration = timedelta(minutes=state_minutes)

                st.write("Running event-based preprocessing with horizon...")
                df_processed = eventbased_target_horizon(df_alarms, df_states, set_horizon, set_state_duration)
                st.session_state["df_processed"] = df_processed
                st.session_state["preprocessing_done"] = True

                csv_data = df_processed.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download preprocessed data",
                    data=csv_data,
                    file_name="preprocessed_target_horizon.csv",
                    mime="text/csv"
                )


        if set_preprocessing_method == 'Time-Window Preprocessing with Aggregated Productivity state':
            time_window_minutes = st.number_input(
            "Enter time window (minutes)",
            min_value=0.0,
            max_value=420.0,
            value=0.0,
            step=0.1,
            format="%.f"
        )
            run_processing = st.button("Run preprocessing")

            if run_processing and time_window_minutes <= 0:
                st.error("The time window must be greater than 0 minutes.")
            elif run_processing:
                set_time_window = timedelta(minutes=time_window_minutes)

                st.write("Running event-based preprocessing with aggregated machine state...")
                df_processed = aggregate_states(df_alarms, df_states, set_time_window)
                st.session_state["df_processed"] = df_processed
                st.session_state["preprocessing_done"] = True
                st.session_state["lookback"] = time_window_minutes  # used by the model page


        if set_preprocessing_method == "Frequency-Based Preprocessing within Fixed Time Windows":
            time_window_minutes = st.number_input(
            "Enter time window (minutes)",
            min_value=0.0,
            max_value=420.0,
            value=0.0,
            step=0.1,
            format="%.f"
        )
            run_processing = st.button("Run preprocessing")

            if run_processing and time_window_minutes <= 0:
                st.error("The time window must be greater than 0 minutes.")
            elif run_processing:
                set_time_window = timedelta(minutes=time_window_minutes)
                st.write("Running process data based on frequency in a specified time window...")
                df_processed = dbn_data_preprocessing2(df_alarms, df_states, set_time_window)
                st.session_state["df_processed"] = df_processed
                st.session_state["preprocessing_done"] = True
                csv_data = df_processed.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download preprocessed data",
                    data=csv_data,
                    file_name="preprocessed_alarms_frequency.csv",
                    mime="text/csv"
                )

        if set_preprocessing_method != "Select…" and st.session_state["preprocessing_done"]:
            # Display previews
            st.markdown("---")
            st.subheader("👀 Previews of Preprocessed Data")
            col1 = st.columns(1)[0]
            with col1:
                if st.session_state["df_processed"] is not None:
                    st.dataframe(color_by_group(st.session_state["df_processed"], "window_group"))

            st.session_state.df_alarms = df_alarms
            st.session_state.df_states = df_states

            st.subheader("📊 Evaluation preprocessing method")
            df_processed = st.session_state["df_processed"]
            # alignment needs one row per alarm with a single alarm_type (event-based and threshold methods)
            can_evaluate = (
                {"startTimestamp", "alarm_type", "target_state"}.issubset(df_processed.columns)
                and not df_processed["alarm_type"].map(lambda v: isinstance(v, list)).any()
            )
            if not can_evaluate:
                st.info("Alignment and orphan rate are only available for the event-based and the threshold method.")
            elif st.button("Compute alignment and orphan rate"):
                alignment_results = alignment_rate(alarm_file, df_processed)
                orphan_results = orphan_ratio(alarm_file, df_processed)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Original alarms", len(alarm_file))
                c2.metric("Preprocessed alarms", len(df_processed))
                c3.metric("Alignment rate", f"{alignment_results:.2f}")
                c4.metric("Orphan rate", f"{orphan_results:.2f}")

        elif set_preprocessing_method == "Select…":
            st.warning("First select a preprocessing method.")


col1, col2 = st.columns(2)
with col1:
    if st.button("⬅ Back to filtering"):
        st.switch_page("pages/filtering.py")
