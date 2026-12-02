import streamlit as st

preprocessing_explanations = {
    "Event-Based Preprocessing with Forecast Horizon": """
    **Event-based preprocessing with forecast horizon**

    - One row per alarm.
    - The target is the machine state after the horizon: among the states that start within the
      horizon, the latest one that lasts at least the state duration (otherwise the longest one).
    - If no state starts within the horizon, the previous target is kept.
    - The state duration ensures transient states are ignored.
    """,

    "Time-Window Preprocessing with Threshold for Productivity state": """
    **Time-window preprocessing with threshold for productivity state**

    - Splits the timeline into consecutive windows of the lookback length; one row per alarm.
    - All alarms in a window get the same target: the state after the horizon following the window
      (same state-duration rule as the event-based method).
    """,

    "Time-Window Preprocessing with Aggregated Productivity state": """
    **Event-based preprocessing with aggregated machine state**

    - Creates time windows and aggregates machine states within each window.
    - Produces a single representative productivity state per window.
    - The target state defined for that specific time window is the state that lasts longer within that time window.
    - Suitable for **descriptive analytics** and **state summarization**.
    """,

    "Frequency-Based Preprocessing within Fixed Time Windows": """
    **Frequency-based preprocessing**

    - Counts alarm occurrences within each time window.
    - Converts raw event data into frequency-based features.
    - Useful for **pattern detection** and **statistical modeling**.
    """
}


def toggle_explanation(selected_method: str, explanations: dict, button_label: str = "Show/Hide explanation"):
    """
    Shows a toggleable explanation for a selected preprocessing method.

    Parameters:
    - selected_method: str → The currently selected method
    - explanations: dict → {method_name: explanation_text}
    - button_label: str → Text for the toggle button
    """

    if "show_explanation" not in st.session_state:
        st.session_state.show_explanation = False

    if selected_method in explanations:
        if st.button(button_label):
            st.session_state.show_explanation = not st.session_state.show_explanation

        if st.session_state.show_explanation:
            st.info(explanations[selected_method])


def color_by_group(df, group_column="window_group"):
    if group_column not in df.columns:
        raise ValueError(f"Column '{group_column}' not found in DataFrame.")

    unique_groups = df[group_column].unique()
    palette = ["#84b7f2", "#e7f0ff"]
    color_map = {group: palette[i % len(palette)] for i, group in enumerate(unique_groups)}

    def apply_color(row):
        return [f"background-color: {color_map[row[group_column]]}"] * len(row)

    return df.style.apply(apply_color, axis=1)
