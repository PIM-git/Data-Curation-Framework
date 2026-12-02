from __future__ import annotations
import pandas as pd

class FaultLinker:
    """Links alarms to the FAULT they precede within a time window."""

    def __init__(self, window_minutes: int = 1):
        self.window_minutes = window_minutes

    def link(self, alarms_df: pd.DataFrame, states_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        faults = states_df[states_df["state"].str.upper() == "FAULT"].copy()
        records: list[dict] = []

        for _, fault in faults.iterrows():
            machine = fault["machineId"]
            fault_time = fault["stateTimeStamp"]
            event_id = fault["eventId"]
            window_start = fault_time - pd.Timedelta(minutes=self.window_minutes)

            related = alarms_df[
                (alarms_df["startTimestamp"] >= window_start)
                & (alarms_df["startTimestamp"] < fault_time)
                & (alarms_df["machineId"] == machine)
            ]

            for _, alarm in related.iterrows():
                records.append(
                    {
                        "eventID": event_id,
                        "startEventId": alarm["startEventId"],
                        "machine": machine,
                        "fault_time": fault_time,
                        "alarm_time": alarm["startTimestamp"],
                        "alarm_type": alarm["alarm_type"],
                        "alarm_msg": alarm["msg"],
                    }
                )

        merged_df = pd.DataFrame(records)
        if not merged_df.empty:
            merged_df["delay_to_fault"] = (
                (merged_df["fault_time"] - merged_df["alarm_time"]).dt.total_seconds() / 60.0
            )
        return merged_df, faults["eventId"].nunique()


