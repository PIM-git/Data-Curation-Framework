from __future__ import annotations
import pandas as pd

class Preprocessor:
    """Cleans timestamps and extracts `alarm_type` from the `msg` text."""

    @staticmethod
    def parse_timestamps(alarms_df: pd.DataFrame, states_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        alarms_df = alarms_df.copy()
        states_df = states_df.copy()
        alarms_df["timestamp"] = pd.to_datetime(alarms_df["startTimestamp"], errors="coerce")
        states_df["timestamp"] = pd.to_datetime(states_df["stateTimeStamp"], errors="coerce")
        return alarms_df, states_df

    @staticmethod
    def add_alarm_type(alarms_df: pd.DataFrame, column_name: str = "msg") -> pd.DataFrame:
        alarms_df = alarms_df.copy()
        alarms_df["alarm_type"] = alarms_df[column_name].apply(
            lambda msg: msg.split("|")[0].strip() if isinstance(msg, str) and "|" in msg else msg
        )
        return alarms_df