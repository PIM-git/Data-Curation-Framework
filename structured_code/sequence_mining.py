from __future__ import annotations
import pandas as pd
from prefixspan import PrefixSpan

class SequenceMiner:
    """PrefixSpan-based frequent subsequences with P(Fault)."""

    def __init__(self, min_support: float = 0.05, minlen: int = 2, maxlen: int = 5):
        self.min_support = min_support
        self.minlen = minlen
        self.maxlen = maxlen

    def mine(self, merged_df: pd.DataFrame) -> pd.DataFrame:
        sequences: list[list[str]] = []
        for _, g in merged_df.groupby("eventID"):
            seq = list(g.sort_values("alarm_time")["alarm_type"]) + ["FAULT"]
            sequences.append(seq)

        ps = PrefixSpan(sequences)
        ps.minlen = self.minlen
        ps.maxlen = self.maxlen
        patterns = ps.frequent(self.min_support)

        results = []
        for support, pattern in patterns:
            pattern_tuple = tuple(pattern)
            total_occ = sum(1 for seq in sequences if all(p in seq for p in pattern_tuple))
            fault_occ = sum(1 for seq in sequences if all(p in seq for p in pattern_tuple) and "FAULT" in seq)
            p_fault = (fault_occ / total_occ) if total_occ else 0.0
            results.append((pattern_tuple, support, p_fault))

        df = pd.DataFrame(results, columns=["Sequence", "Support", "P(Fault)"]).sort_values(by="P(Fault)", ascending=False)
        return df

    @staticmethod
    def add_support_pct(seq_results: pd.DataFrame, total_sequences: int) -> pd.DataFrame:
        df = seq_results.copy()
        df["support_pct"] = 100.0 * df["Support"] / float(total_sequences)
        df["seq_len"] = df["Sequence"].apply(len)
        return df