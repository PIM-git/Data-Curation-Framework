from __future__ import annotations
import pandas as pd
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