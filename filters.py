import pandas as pd
import streamlit as st
from datetime import timedelta


"""
A precision of 1.0 indicates that an alarm is triggered only before a fault,
while a 0.2 precision indicates that only 20% of the times it got triggered it actually preceded a fault.
Recall shows what percentage of fault events were preceded by a specific alarm, if the recall is 1.0 it means
these alarms preceded every fault event.
"""

def precision_recall_filter(metrics_df, alarms_df, precision_value: float = 0.3, recall_value: float = 0.1):
    alarms_to_exclude = {}
    df = metrics_df.copy()
    # exclude alarms whose recall AND precision are both below the thresholds
    for _, row in df.iterrows():
        if row["recall"] < recall_value and row["precision"] < precision_value:
            alarms_to_exclude[int(row["alarm_type"])] = {
                "recall": float(row["recall"]),
                "precision": float(row["precision"])
            }
    alarms_to_exclude_ids = set(alarms_to_exclude.keys())


    #  Filter out those alarms from alarms_df
    cleaned_alarms_df = alarms_df[~pd.to_numeric(alarms_df["alarm_type"], errors="coerce").isin(alarms_to_exclude_ids)].copy()
    st.write(alarms_to_exclude_ids)
    st.info(f"Removed {len(alarms_to_exclude_ids)} alarm(s). Original length: {alarms_df.shape[0]} | Remaining rows: {cleaned_alarms_df.shape[0]}")

    return cleaned_alarms_df







def remove_messages(original_alarms, key_suffix=""):
    """
    Show unique alarm IDs and their messages, allow the user to select
    which alarm IDs to exclude, and return the cleaned preprocessed DataFrame.

    Parameters:
    - original_alarms: pd.DataFrame with original alarm file
    - key_suffix: optional string to make Streamlit keys unique

    Returns:
    - list of selected alarm IDs (int)
    """

    # Build dictionary of alarm_type -> messages
    dict_alarms = {}
    alarms_df = original_alarms.copy()
    alarms_df["alarm_type"] = alarms_df["msg"].apply(
        lambda msg: msg.split("|")[0].strip() if isinstance(msg, str) and "|" in msg else msg
    )
    def short_msg(msg):
        if not (isinstance(msg, str) and "|" in msg):
            return msg
        parts = msg.split("|")
        return parts[1].strip() + "|" + parts[4].strip() if len(parts) > 4 else "|".join(p.strip() for p in parts[1:])

    alarms_df["alarm_msg"] = alarms_df["msg"].apply(short_msg)


    for _, row in alarms_df.iterrows():
        if row["alarm_type"] not in dict_alarms:
            dict_alarms[row["alarm_type"]] = {"msg": [row["alarm_msg"]]}
        elif row["alarm_msg"] not in dict_alarms[row["alarm_type"]]["msg"]:
            dict_alarms[row["alarm_type"]]["msg"].append(row["alarm_msg"])


    def display_extract_alarms(dict_alarms):

        # Convert to DataFrame for display
        df_display = pd.DataFrame([
            {"alarm_type": k, "messages": v["msg"]}
            for k, v in dict_alarms.items()
        ])


        ids_messages = df_display.apply(
            lambda row: f"{row['alarm_type']} - {', '.join(map(str, row['messages']))}".strip(),
            axis=1
        ).tolist()


        # Streamlit multiselect to choose alarms to remove
        user_selection = st.multiselect(
            "Select alarm to exclude:",
            options=ids_messages,
            key=f"exclude_alarms_{key_suffix}"
        )

        return user_selection

    alarm_selected = [int(s.split(" - ", 1)[0]) for s in display_extract_alarms(dict_alarms)]


    return alarm_selected






def apply_filtering_on_messages(preprocessed_alarms_df, alarm_selected):
    cleaned_alarms_df = preprocessed_alarms_df[
            ~preprocessed_alarms_df["alarm_type"].isin(alarm_selected)
        ].copy()
    return cleaned_alarms_df






def filter_duration(df, duration_alarms: timedelta = timedelta(seconds=3)):
    new_df = df.copy()  # do not modify the DataFrame stored in session state
    new_df["timestamp"] = pd.to_datetime(new_df["startTimestamp"], errors="coerce")
    new_df["endTimestamp"] = pd.to_datetime(new_df["endTimestamp"], errors="coerce")
    # Drop rows with invalid timestamps
    new_df = new_df.dropna(subset=["timestamp", "endTimestamp"])

    # Calculate duration
    new_df["duration_alarm"] = new_df["endTimestamp"] - new_df["timestamp"]

    # Ensure duration_alarms is a timedelta
    if not isinstance(duration_alarms, timedelta):
        raise TypeError(f"duration_alarms must be a timedelta, got {type(duration_alarms)}")


    new_df = new_df[new_df["duration_alarm"] > duration_alarms]
    removed_count = df.shape[0] - new_df.shape[0]
    st.info(f"Removed {removed_count} alarm rows. Original length: {df.shape[0]} | Remaining rows: {new_df.shape[0]}")

    duration_stats = {
        "mean_duration_seconds": new_df["duration_alarm"].dt.total_seconds().mean(),
        "max_duration_seconds": new_df["duration_alarm"].dt.total_seconds().max(),
        "min_duration_seconds": new_df["duration_alarm"].dt.total_seconds().min(),
    }
    new_df["duration_alarm"] = new_df["duration_alarm"].dt.total_seconds()

    return new_df, duration_stats


