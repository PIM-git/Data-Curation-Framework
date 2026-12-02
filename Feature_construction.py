from __future__ import annotations
import pandas as pd
import numpy as np
from datetime import timedelta
from patterns import PatternMiner
from sklearn.preprocessing import LabelEncoder
from eventbased_pre import create_time_array, prepare_alarms_and_states, lookback_window, assign_target_horizon, eventbased_target_horizon

class FeatureBuilder:
    def __init__(
        self,
        min_support=0.05,
        lookback_minutes=10,
        #future_horizon_minutes=10,
        prod_threshold=0.5,
        #future_threshold=0.5,
        top_k_combos=3,
    ):
        self.min_support = min_support
        self.lookback = pd.Timedelta(minutes=lookback_minutes)
        #self.future_horizon = pd.Timedelta(minutes=future_horizon_minutes)
        self.prod_threshold = prod_threshold
        #self.future_threshold = future_threshold
        self.top_k_combos = top_k_combos

        self.pattern_miner = PatternMiner(min_support=min_support)
        self.state_encoder = LabelEncoder()
        self.top_combos = []

    def build_features(self, alarms_df: pd.DataFrame, states_df: pd.DataFrame, df_features: pd.DataFrame) -> pd.DataFrame:

        window_starts, window_ends, n_windows = create_time_array(alarms_df, states_df, lookback=self.lookback)
        

        # ======================
        # Lookback Windows
        # ======================
        #lookback_sec = self.lookback.total_seconds()
        all_alarm_codes = alarms_df["alarm_code"].unique()

        # ======================
        # Feature DataFrame vorbereiten
        # ======================

        df_features["pct_productive"] = np.zeros(n_windows)
        df_features["prod_changes"] = np.zeros(n_windows)
        
        for code in all_alarm_codes:
            df_features[f"freq_alarm_{code}"] = np.zeros(n_windows)
            df_features[f"time_since_last_{code}"] = np.full(n_windows, np.nan)

        # ======================
        # Top-K Combos
        # ======================
        if not self.top_combos:
            top_itemsets = self.pattern_miner.mine_all_combinations(
                alarms_df=alarms_df,
                lookback_minutes=int(self.lookback.total_seconds() / 60),
                top_k=self.top_k_combos
            )
            self.top_combos = [tuple(sorted(row["itemsets"])) for _, row in top_itemsets.iterrows()]

        for combo in self.top_combos:
            combo_name = "_".join(map(str, combo))
            df_features[f"freq_combo_{combo_name}"] = np.zeros(n_windows)

        #df_features = pd.DataFrame(feature_data)

        # ======================
        # pct_productive & prod_changes (vectorized)
        # ======================
        state_times = states_df["timestamp_sec"].values
        durations = states_df["duration_seconds"].values
        productive = states_df["productive"].values
        cum_durations = np.cumsum(durations)
        cum_prod = np.cumsum(durations * productive)

        start_idx = np.searchsorted(state_times, window_starts, side='left')
        end_idx = np.searchsorted(state_times, window_ends, side='right')

        total_durations = cum_durations[end_idx - 1] - np.where(start_idx > 0, cum_durations[start_idx - 1], 0)
        productive_durations = cum_prod[end_idx - 1] - np.where(start_idx > 0, cum_prod[start_idx - 1], 0)
        df_features["pct_productive"] = np.where(total_durations > 0, productive_durations / total_durations, 0)

        # prod_changes vectorized
        for i, (s, e) in enumerate(zip(start_idx, end_idx)):
            df_features.at[i, "prod_changes"] = np.sum(np.abs(np.diff(productive[s:e]))) if e - s > 1 else 0

        # ======================
        # freq_alarm & time_since_last (vectorized)
        # ======================
        for code in all_alarm_codes:
            times = alarms_df.loc[alarms_df["alarm_code"] == code, "timestamp_sec"].values
            s_idx = np.searchsorted(times, window_starts, side='left')
            e_idx = np.searchsorted(times, window_ends, side='right')
            df_features[f"freq_alarm_{code}"] = e_idx - s_idx
            last_idx = np.searchsorted(times, window_ends, side='right') - 1
            df_features[f"time_since_last_{code}"] = np.where(last_idx >= 0, window_ends - times[last_idx], np.nan)

        # ======================
        # Top-K Combo Frequencies (vectorisiert)
        # ======================
        #alarms_sec_set = [set(alarms_df.loc[(alarms_df["timestamp_sec"] >= ws) & (alarms_df["timestamp_sec"] < we), "alarm_code"]) for ws, we in zip(window_starts, window_ends)]
        for combo in self.top_combos:
            combo_name = "_".join(map(str, combo))
            combo_set = set(combo)
            df_features[f"freq_combo_{combo_name}"] = [int(combo_set.issubset(a)) for a in  df_features["alarm_ids"]]

        # ======================
        # Future Target (vectorized)
        # ======================
        """future_sec = self.future_horizon.total_seconds()
        future_end_idx = np.searchsorted(state_times, window_ends + future_sec, side='right')
        targets = np.zeros(n_windows, dtype=int)
        for i, e_idx in enumerate(future_end_idx):
            s_idx = np.searchsorted(state_times, window_ends[i], side='left')
            total = cum_durations[e_idx - 1] - (cum_durations[s_idx - 1] if s_idx > 0 else 0)
            prod = cum_prod[e_idx - 1] - (cum_prod[s_idx - 1] if s_idx > 0 else 0)
            pct = prod / total if total > 0 else 0
            targets[i] = int(pct >= self.future_threshold)
        df_features["target_future_productive"] = targets"""

        # ======================
        # Minuten statt Sekunden
        # ======================
        df_features["window_start_min"] = df_features["window_start_sec"] / 60
        df_features["window_end_min"] = df_features["window_end_sec"] / 60
        for code in all_alarm_codes:
            df_features[f"time_since_last_{code}"] /= 60

        # ======================
        # Summary columns
        # ======================
        df_features["alarms_summary"] = [
            ", ".join([f"{c}:{int(row[f'freq_alarm_{c}'])}" for c in all_alarm_codes if row[f'freq_alarm_{c}'] > 0])
            for _, row in df_features.iterrows()
        ]
        df_features["time_since_last_summary"] = [
            ", ".join([f"{c}:{row[f'time_since_last_{c}']:.1f}min" for c in all_alarm_codes if not np.isnan(row[f'time_since_last_{c}'])])
            for _, row in df_features.iterrows()
        ]

        return df_features