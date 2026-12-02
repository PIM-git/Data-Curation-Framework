# -*- coding: utf-8 -*-
from __future__ import annotations
import pandas as pd
from collections import deque
from mlxtend.frequent_patterns import fpgrowth, association_rules
from sklearn.preprocessing import MultiLabelBinarizer

class PatternMiner:
    """Frequent itemset + association rules where FAULT is a consequent."""

    def __init__(self, min_support: float = 0.05, min_confidence: float = 0.5):
        self.min_support = min_support
        self.min_confidence = min_confidence

    def mine(self, merged_df: pd.DataFrame) -> pd.DataFrame:
        transactions = merged_df.groupby("eventID")["alarm_type"].apply(set).tolist()
        transactions = [list(t) + ["FAULT"] for t in transactions]

        mlb = MultiLabelBinarizer()
        onehot = pd.DataFrame(mlb.fit_transform(transactions), columns=mlb.classes_).astype(bool)

        itemsets = fpgrowth(onehot, min_support=self.min_support, use_colnames=True)
        rules = association_rules(itemsets, metric="confidence", min_threshold=self.min_confidence)
        rules = rules[
            rules["consequents"].apply(lambda x: "FAULT" in x)
            & rules["antecedents"].apply(lambda x: len(x) >= 2)
        ]
        return rules.sort_values(by="confidence", ascending=False)

    def mine_all_combinations(
        self,
        alarms_df: pd.DataFrame,
        lookback_minutes: int,
        top_k: int = 5
    ) -> pd.DataFrame:

        alarms_df = alarms_df.sort_values("timestamp_sec").reset_index(drop=True)

        lookback_sec = lookback_minutes * 60
        timestamps = alarms_df["timestamp_sec"].values
        codes = alarms_df["alarm_code"].values

        all_transactions = []

        window = deque()
        left = 0

        # --- O(n) Sliding Window ---
        for right in range(len(timestamps)):
            window.append(codes[right])

            while timestamps[right] - timestamps[left] > lookback_sec:
                window.popleft()
                left += 1

            unique_codes = set(window)
            if len(unique_codes) >= 2:
                all_transactions.append(list(unique_codes))

        if not all_transactions:
            return pd.DataFrame(columns=["itemsets", "support"])

        mlb = MultiLabelBinarizer()
        onehot = pd.DataFrame(
            mlb.fit_transform(all_transactions),
            columns=mlb.classes_
        ).astype(bool)

        itemsets = fpgrowth(
            onehot,
            min_support=self.min_support,
            use_colnames=True
        )

        itemsets["length"] = itemsets["itemsets"].apply(len)
        itemsets = itemsets[itemsets["length"] >= 2]

        return (
            itemsets
            .sort_values("support", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )
