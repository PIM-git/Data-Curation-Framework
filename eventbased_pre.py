import pandas as pd
from datetime import timedelta
import numpy as np
from pathlib import Path


def prepare_alarms_and_states(alarms_df, states_df):

    alarms_df = alarms_df.copy()
    states_df = states_df.copy().reset_index(drop=True)

    # Convert to datetime
    alarms_df['endTimestamp'] = pd.to_datetime(alarms_df['endTimestamp'], errors="coerce")
    alarms_df["startTimestamp"] = pd.to_datetime(alarms_df["startTimestamp"], errors="coerce")
    states_df["timestamp"] = pd.to_datetime(states_df["stateTimeStamp"], errors="coerce")
    alarms_df = alarms_df.dropna(subset=["startTimestamp"]).sort_values("startTimestamp")
    states_df = states_df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    alarms_df = alarms_df.sort_values(["startTimestamp"]).reset_index(drop=True)
    alarms_df['\u0394t'] = (alarms_df["startTimestamp"] - alarms_df["startTimestamp"].shift(1)).dt.total_seconds().fillna(0)

    min_ts = min(alarms_df["startTimestamp"].min(), states_df["timestamp"].min())
    alarms_df["timestamp_sec"] = (alarms_df["startTimestamp"] - min_ts).dt.total_seconds()
    alarms_df["timestamp_sec_end"] = (alarms_df['endTimestamp'] - min_ts).dt.total_seconds()
    states_df["timestamp_sec"] = (states_df["timestamp"] - min_ts).dt.total_seconds()
    states_df["timestamp_sec_end"] = states_df["timestamp_sec"].shift(-1)

    states_df["duration_seconds"] = states_df["timestamp_sec"].shift(-1) - states_df["timestamp_sec"]
    states_df["productive"] = states_df["productive"].astype(bool)


    return alarms_df, states_df


def create_time_array(alarms_df, states_df, lookback):
    lookback_sec = lookback.total_seconds()
    if lookback_sec <= 0:
        raise ValueError("The time window must be greater than 0 minutes.")
    start_time = 0
    end_time = max(alarms_df["timestamp_sec"].dropna().max(), states_df["timestamp_sec"].dropna().max())
    window_ends = np.arange(start_time + lookback_sec, end_time + 1, lookback_sec)
    window_starts = window_ends - lookback_sec
    n_windows = len(window_ends)

    return window_starts, window_ends, n_windows


def compute_target_state_horizon(valid_states, prev_target_state, state_threshold):
    # the last state has no known duration; without this, idxmax crashed when it was the only state
    valid_states = valid_states.dropna(subset=["duration_seconds"])
    if valid_states.empty:
        return prev_target_state

    else:
        for _, state in valid_states.iloc[::-1].iterrows():
            if state["duration_seconds"] >= state_threshold.total_seconds():
                return state["productive"]

        # If no row met threshold, fallback to max duration row
        max_idx = valid_states["duration_seconds"].idxmax()
        return valid_states.loc[max_idx, "productive"]




def lookback_window(alarms_df, states_df, lookback=timedelta(minutes=20), future_horizon =timedelta(minutes=10), future_threshold=0.5):

    window_starts, window_ends, n_windows = create_time_array(alarms_df, states_df, lookback=lookback)

    feature_data = {
            "window_start_sec": window_starts,
            "window_end_sec": window_ends,
        }



    df_features = pd.DataFrame(feature_data)

    # -----------------------------
    # Alarm IDs per window
    # -----------------------------
    alarm_times = alarms_df["timestamp_sec"].values
    alarm_ids = alarms_df["alarm_type"].values
    alarm_delta = alarms_df['\u0394t'].values

    df_features["alarm_type"] = [
        sorted(set(alarm_ids[(alarm_times >= ws) & (alarm_times < we)]))
        for ws, we in zip(window_starts, window_ends)
    ]

    df_features['\u0394t'] = [
        sorted(set(alarm_delta[(alarm_times >= ws) & (alarm_times < we)]))
        for ws, we in zip(window_starts, window_ends)
    ]

    df_features["window_group"] = df_features.index + 1



    state_times = states_df["timestamp_sec"].values
    durations = states_df["duration_seconds"].values
    productive = states_df["productive"].values
    cum_durations = np.cumsum(durations)
    cum_prod = np.cumsum(durations * productive)


    future_sec = future_horizon.total_seconds()
    future_end_idx = np.searchsorted(state_times, window_ends + future_sec, side='right')
    targets = np.zeros(n_windows, dtype=int)
    for i, e_idx in enumerate(future_end_idx):
        s_idx = np.searchsorted(state_times, window_ends[i], side='left')
        total = cum_durations[e_idx - 1] - (cum_durations[s_idx - 1] if s_idx > 0 else 0)
        prod = cum_prod[e_idx - 1] - (cum_prod[s_idx - 1] if s_idx > 0 else 0)
        pct = prod / total if total > 0 else 0
        targets[i] = int(pct >= future_threshold)

    df_features["target_state"] = targets


    return pd.DataFrame(df_features)


def assign_target_horizon(alarms_df, states_df, window_size: timedelta= timedelta(minutes=20), horizon: timedelta= timedelta(minutes=30), state_threshold: timedelta= timedelta(minutes=5)):
    window_id = 0
    prev_target_state = states_df.iloc[0]["productive"]
    end_time = alarms_df.iloc[0]["startTimestamp"] + window_size
    window_starts, window_ends, n_windows = create_time_array(alarms_df, states_df, lookback=window_size)
    df_features = []


    for ws, we in zip(window_starts, window_ends):
        target_time = we + horizon.total_seconds()

        # Get alarms in this 20-min window
        window_alarms = alarms_df[(alarms_df["timestamp_sec"] >= ws) & (alarms_df["timestamp_sec"] <= we)]
        valid_states = states_df[(states_df["timestamp_sec"] >= we) & (states_df["timestamp_sec"] <= target_time)].copy()
        window_id += 1
        if window_alarms.empty:
            alarm_ids = []
            delta_ts = []
            start_time = end_time
            target_state = compute_target_state_horizon(valid_states, prev_target_state, state_threshold)


        else:

            alarm_ids = sorted(set(window_alarms["alarm_type"].values))
            delta_ts = sorted(set(window_alarms["Δt"].values))
            start_time = window_alarms.iloc[0]["startTimestamp"]
            end_time = window_alarms.iloc[-1]["startTimestamp"]
            target_state = compute_target_state_horizon(valid_states, prev_target_state, state_threshold)


            prev_target_state = target_state


        row = {
        "startTimestamp": start_time,
        "window_group": window_id,
        "window_start_sec": ws,
        "window_end_sec": we,
        "alarm_type": alarm_ids,
        "\u0394t": delta_ts,
        "target_state": target_state
    }
        df_features.append(row)



    return pd.DataFrame(df_features)



def assign_target_horizon_rowwise(alarms_df, states_df, window_size: timedelta= timedelta(minutes=20), horizon: timedelta= timedelta(minutes=30), state_threshold: timedelta= timedelta(minutes=5)):
    window_id = 0
    prev_target_state = states_df.iloc[0]["productive"]
    end_time = alarms_df.iloc[0]["startTimestamp"] + window_size
    window_starts, window_ends, n_windows = create_time_array(alarms_df, states_df, lookback=window_size)
    df_features = []


    for ws, we in zip(window_starts, window_ends):
        target_time = we + horizon.total_seconds()

        window_alarms = alarms_df[
            (alarms_df["timestamp_sec"] >= ws) &
            (alarms_df["timestamp_sec"] <= we)
        ]

        valid_states = states_df[
            (states_df["timestamp_sec"] >= we) &
            (states_df["timestamp_sec"] <= target_time)
        ].copy()

        window_id += 1

        # If no state starts in the horizon, the machine keeps the state it has at the window end.
        # Use that state as fallback (previously: the previous window's target, which missed state
        # changes between the end of the previous horizon and this window end).
        active = states_df[states_df["timestamp_sec"] <= we]
        state_at_we = active.iloc[-1]["productive"] if not active.empty else prev_target_state

        target_state = compute_target_state_horizon(
            valid_states,
            state_at_we,
            state_threshold
        )
        prev_target_state = target_state

        # Skip empty windows if desired
        if window_alarms.empty:
            continue

        # One output row per alarm
        for _, alarm in window_alarms.iterrows():
            df_features.append({
                "startTimestamp": alarm["startTimestamp"],
                "alarm_type": alarm["alarm_type"],
                "Δt": alarm["Δt"],
                "window_group": window_id,
                "window_start_sec": ws,
                "window_end_sec": we,
                "target_state": target_state
            })



    return pd.DataFrame(df_features)



def aggregate_states(alarms_df, states_df, window_size: timedelta= timedelta(minutes=5)):
    window_id = 0
    prev_target_state = 0
    end_time = None
    window_starts, window_ends, _ = create_time_array(alarms_df, states_df, lookback=window_size)
    productive_state = 1
    non_productive_state = 0
    df_features = []

    for ws, we in zip(window_starts, window_ends):


        # Get alarms in this 20-min window
        window_alarms = alarms_df[(alarms_df["timestamp_sec"] >= ws) & (alarms_df["timestamp_sec"] <= we)].copy()
        window_id += 1


        if window_alarms.empty:
            alarm_ids = []
            delta_ts = []
            start_time = end_time + window_size if end_time is not None else None
            target_state = prev_target_state


        else:
            alarm_ids = sorted(set(window_alarms["alarm_type"].values))
            delta_ts = sorted(set(window_alarms["Δt"].values))
            start_time = window_alarms.iloc[0]["startTimestamp"]
            end_time = window_alarms.iloc[-1]["startTimestamp"]

            valid_states = states_df[(states_df["timestamp_sec"] >= ws) & (states_df["timestamp_sec"] <= we)].copy()

            valid_states["duration"] = valid_states["timestamp_sec"].shift(-1, fill_value=we) - valid_states["timestamp_sec"]
            # Sum total productive and unproductive time
            productive = valid_states.loc[valid_states["productive"] == True, "duration"].sum()
            unproductive = valid_states.loc[valid_states["productive"] == False, "duration"].sum()


            target_state =  productive_state if productive > unproductive else non_productive_state

            if valid_states.empty:
                target_state = prev_target_state

        prev_target_state =  target_state

        row = {
        "startTimestamp": start_time,
        "window_group": window_id,
        "window_start_sec": ws,
        "window_end_sec": we,
        "alarm_type": alarm_ids,
        "\u0394t": delta_ts,
        "target_state": target_state
    }
        df_features.append(row)

    df = pd.DataFrame(df_features)

    df["n_alarms"] = df["alarm_type"].apply(len)
    return df


def eventbased_target_horizon(alarms_df, states_df, horizon: timedelta= timedelta(minutes=30), state_threshold: timedelta= timedelta(minutes=5)):
    faults = alarms_df.copy()
    window_id = 0
    records: list[dict] = []
    prev_target_state = None

    for _, fault in faults.iterrows():
        window_id += 1
        fault_time = fault["startTimestamp"]
        horizon_time = fault["startTimestamp"] + horizon
        future_states = states_df[(states_df["timestamp"] > fault_time) &
                          (states_df["timestamp"] <= horizon_time)]

        future_states = future_states.dropna(subset=["duration_seconds"])
        target_state = compute_target_state_horizon(
            future_states,
            prev_target_state,
            state_threshold
        )


        records.append({
                "startTimestamp": fault_time,
                "alarm_type": fault["alarm_type"],
                "start_alarm": fault["startTimestamp"],
                "end_alarm": fault['endTimestamp'],
                "window_start_sec": fault["timestamp_sec"],
                "window_end_sec": fault["timestamp_sec_end"],
                "window_group": window_id,
                "target_state": target_state
            })

        prev_target_state = target_state


    return pd.DataFrame(records)




def dbn_data_preprocessing2(alarms_df, states_df, window_size: timedelta= timedelta(minutes=20)):
    productive_state = 1
    window_id = 0
    non_productive_state = 0
    prev_target_state = 0
    window_starts, window_ends, n_windows = create_time_array(alarms_df, states_df, lookback=window_size)
    unique_alarms = list(alarms_df["alarm_type"].unique())

    new_df = pd.DataFrame(columns=["timestamp", "target_state"] + unique_alarms)
    for ws, we in zip(window_starts, window_ends):
        window_id += 1
        target_state = None


        # Filter events within this 20-min window
        window_df = alarms_df[
            (alarms_df["timestamp_sec"] >= ws) &
            (alarms_df["timestamp_sec"] < we)
        ]

        if window_df.empty:

            continue
        else:
            # Option 1: most frequent target_state in the window
            valid_states = states_df[(states_df["timestamp_sec"] >= ws) & (states_df["timestamp_sec"] <= we)].copy()
            valid_states["duration"] = valid_states["timestamp_sec"].shift(-1, fill_value=we) - valid_states["timestamp_sec"]
            # Sum total productive and unproductive time
            productive = valid_states.loc[valid_states["productive"] == True, "duration"].sum()
            unproductive = valid_states.loc[valid_states["productive"] == False, "duration"].sum()

            target_state = productive_state if productive > unproductive else non_productive_state

            if valid_states.empty:
                target_state = prev_target_state

        prev_target_state =  target_state

        # Count how many times each alarm occurs in this window
        freq_counts = window_df["alarm_type"].value_counts()
        # Create one row of results for this window
        row = {"timestamp": ws, "target_state": target_state, 'window_group': window_id}
        for alarm in unique_alarms:
            row[alarm] = freq_counts.get(alarm, 0)

        # Append the row to the new DataFrame
        new_df = pd.concat([new_df, pd.DataFrame([row])], ignore_index=True)
    return new_df



