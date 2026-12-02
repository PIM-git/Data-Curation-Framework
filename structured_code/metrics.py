from __future__ import annotations
import pandas as pd

class AlarmMetrics:
    """Computes precision/recall/impact per alarm type using unique fault events."""

    @staticmethod
    def summarize(merged_df: pd.DataFrame, alarms_df: pd.DataFrame, total_failures: int) -> pd.DataFrame:
        total_alarm_counts = alarms_df["alarm_type"].value_counts()
        alarm_event_counts = merged_df[["alarm_type", "startEventId"]].drop_duplicates()
        failures_triggered = alarm_event_counts["alarm_type"].value_counts()

        summary = (
            merged_df.groupby("alarm_type").agg(
                frequency=("alarm_type", "count"),
                avg_delay=("delay_to_fault", "mean"),
            )
        ).reset_index()

        summary["support"] = summary["alarm_type"].map(total_alarm_counts).fillna(0)
        summary["failures_triggered"] = summary["alarm_type"].map(failures_triggered).fillna(0)
        summary["precision"] = summary["failures_triggered"] / summary["support"].replace(0, pd.NA)
        summary["recall"] = summary["failures_triggered"] / max(total_failures, 1)
        summary["impact_score"] = summary["frequency"] / summary["avg_delay"].replace(0, pd.NA)

        return summary.sort_values(by="impact_score", ascending=False)