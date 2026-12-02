from __future__ import annotations
import pandas as pd

class Preprocessor:
    """Cleans timestamps and extracts `alarm_type` from the `msg` text."""

    @staticmethod
    def parse_timestamps(alarms_df: pd.DataFrame, states_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        alarms_df = alarms_df.copy()
        states_df = states_df.copy()
        alarms_df["startTimestamp"] = pd.to_datetime(alarms_df["startTimestamp"], format='mixed', errors="coerce").dt.strftime('%Y-%m-%d %H:%M:%S.%f')
        alarms_df["startTimestamp"] = pd.to_datetime(alarms_df["startTimestamp"], errors="coerce")
        alarms_df["endTimestamp"] = pd.to_datetime(alarms_df["endTimestamp"], errors="coerce")
        states_df["stateTimeStamp"] = pd.to_datetime(states_df["stateTimeStamp"], errors="coerce")
        return alarms_df, states_df

    @staticmethod
    def add_alarm_type(alarms_df: pd.DataFrame, column_name: str = "msg") -> pd.DataFrame:
        alarms_df = alarms_df.copy()
        alarms_df["alarm_type"] = alarms_df[column_name].apply(
            lambda msg: msg.split("|")[0].strip() if isinstance(msg, str) and "|" in msg else msg
        )
        alarms_df["alarm_type"] = pd.to_numeric(alarms_df["alarm_type"], errors="coerce")
        alarms_df = alarms_df.dropna(subset=["alarm_type"])  # rows without an alarm number crashed astype(int)
        alarms_df["alarm_type"] = alarms_df["alarm_type"].astype(int)
        alarms_df["alarm_state"] = alarms_df[column_name].apply(
            lambda msg: msg.split("|")[1].strip() if isinstance(msg, str) and "|" in msg else msg
        )
        important_columns = ["startTimestamp", "endTimestamp", "startEventId",  "machineId", "msg", "alarm_type", "alarm_state"]
        alarms_clean = alarms_df[important_columns]
        alarms_clean = alarms_clean.sort_values(by="startTimestamp", ascending=True)
        return alarms_clean

    @staticmethod
    def productivity_states(states_df: pd.DataFrame) -> pd.DataFrame:
        states_df = states_df.sort_values(by="stateTimeStamp", ascending=True)
        important_columns = ["stateTimeStamp", "productive"]
        new_states_df = states_df[important_columns].copy()
        return new_states_df


    @staticmethod
    def assign_states(alarms_clean, new_states_df):
        new_states_df = new_states_df.copy()
        new_states_df = new_states_df.sort_values("stateTimeStamp")
        new_states_df["state_start"] = new_states_df["stateTimeStamp"]
        new_states_df["state_end"] = new_states_df["stateTimeStamp"].shift(-1)

        # last state continues indefinitely
        new_states_df["state_end"] = new_states_df["state_end"].fillna(pd.Timestamp.max)

        alarms_clean = alarms_clean.copy()
        assigned_states = []

        for _, alarm in alarms_clean.iterrows():
            t = alarm["startTimestamp"]

            match = new_states_df[
                (new_states_df["state_start"] <= t) &
                (t < new_states_df["state_end"])
            ]

            if not match.empty:
                assigned_states.append(match.iloc[0]["productive"])
            else:
                assigned_states.append(None)

        alarms_clean["target_state"] = assigned_states
        alarms_clean = alarms_clean.sort_values(by="startTimestamp", ascending=True)
        return alarms_clean