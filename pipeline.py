from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from preprocessing import Preprocessor
from link_fault import FaultLinker
from metrics import AlarmMetrics
from patterns import PatternMiner
from sequence_mining import SequenceMiner
from viz import Visualizer
from Feature_construction import FeatureBuilder
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

@dataclass
class PipelineOutputs:
    alarms_df: pd.DataFrame
    states_df: pd.DataFrame
    merged_df: pd.DataFrame
    summary: pd.DataFrame
    categorized_summary: pd.DataFrame
    seq_results: pd.DataFrame
    rules_df: pd.DataFrame

class AlarmFaultPipeline:
    def __init__(self, window_minutes=1, min_support=0.05, min_confidence=0.5, show_plots=True):
        self.pre = Preprocessor()
        self.linker = FaultLinker(window_minutes=window_minutes)
        self.metrics = AlarmMetrics()
        self.patterns = PatternMiner(min_support=min_support, min_confidence=min_confidence)
        self.seqs = SequenceMiner(min_support=min_support)
        self.viz = Visualizer(show=show_plots)

    def run(self, alarms_df: pd.DataFrame, states_df: pd.DataFrame, do_plots=True) -> PipelineOutputs:
        alarms_df, states_df = self.pre.parse_timestamps(alarms_df, states_df)
        alarms_df = self.pre.add_alarm_type(alarms_df)
        alarms_df = self.pre.add_alarm_type_catogorized(alarms_df)
        merged_df, total_failures = self.linker.link(alarms_df, states_df)
        rules_df = self.patterns.mine(merged_df)
        summary = self.metrics.summarize(merged_df, alarms_df, total_failures)
        categorized_summary = summary.groupby("alarm_type").agg({
            "impact_score": "mean",
            "frequency": "sum"
            }).reset_index()
        
        sequences = merged_df.groupby("eventID")["alarm_type"].apply(lambda s: list(s.sort_values())).tolist()
        seq_results = self.seqs.mine(merged_df)
        seq_results = self.seqs.add_support_pct(seq_results, total_sequences=len(sequences))
        if do_plots:
            #self.viz.top_alarms(summary)
            """
            self.viz.top_alarms_catogorized(categorized_summary)
            self.viz.recall(summary)
            self.viz.precision(summary)
            self.viz.alarm_combo_graph(rules_df, summary)
            """
            #self.viz.precision_recall(summary)
            """
            self.viz.top_sequences_by_pf(seq_results)
            """
            #self.viz.support_vs_pf(seq_results)
        return PipelineOutputs(alarms_df, states_df, merged_df, summary, categorized_summary, seq_results, rules_df)


class AlarmFaultPipeline_4_metrics:
    def __init__(self, window_minutes=1, min_support=0.05, min_confidence=0.5):
        self.linker = FaultLinker(window_minutes=window_minutes)
        self.metrics = AlarmMetrics()
        
        
    def run(self, alarms_df_preporcessed: pd.DataFrame, states_df_pre: pd.DataFrame) -> PipelineOutputs:
        merged_df, total_failures = self.linker.link(alarms_df_preporcessed, states_df_pre)
        summary = self.metrics.summarize(merged_df, alarms_df_preporcessed, total_failures)

        return pd.DataFrame(summary)



class XGBoostPipeline:
    def __init__(
        self,
        feature_builder=None,
        test_size: float = 0.25,
        random_state: int = 42,
        decision_threshold: float = 0.2,   # aggressiver Threshold für positive Klasse
    ):
        self.feature_builder = feature_builder
        self.test_size = test_size
        self.random_state = random_state
        self.decision_threshold = decision_threshold

        # ⚡ stärkere Hyperparameter für seltene Klasse
        self.model = XGBClassifier(
            n_estimators=500,
            max_depth=4,
            min_child_weight=1,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            tree_method="hist",
            random_state=random_state
        )

    # =====================================================
    # TRAIN
    # =====================================================
    def train(self, df_features: pd.DataFrame):
        """
        Train XGBoost with oversampling for positive class.
        Removes non-numeric columns automatically.
        """

        if "target_future_productive" not in df_features.columns:
            raise ValueError("target_future_productive not found in features")

        y = df_features["target_future_productive"]
        X = df_features.drop(columns=["target_future_productive"], errors="ignore")
        X = X.select_dtypes(include=[np.number, bool])

        # Time-based split
        split_idx = int(len(X) * (1 - self.test_size))
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        # -----------------------------
        # Class imbalance handling via oversampling
        # -----------------------------
        ros = RandomOverSampler(random_state=self.random_state)
        X_train_res, y_train_res = ros.fit_resample(X_train, y_train)

        pos = (y_train_res == 1).sum()
        neg = (y_train_res == 0).sum()
        scale_pos_weight = neg / pos
        self.model.set_params(scale_pos_weight=scale_pos_weight)
        print(f"[INFO] Training with {pos} positive samples, scale_pos_weight={scale_pos_weight:.2f}")

        # Fit model
        self.model.fit(X_train_res, y_train_res)

        return X_train, X_test, y_train, y_test

    # =====================================================
    # PREDICT with threshold
    # =====================================================
    def predict(self, df_features: pd.DataFrame):
        X = df_features.drop(columns=["target_future_productive"], errors="ignore")
        X = X.select_dtypes(include=[np.number, bool])
        proba = self.model.predict_proba(X)[:, 1]
        return (proba >= self.decision_threshold).astype(int)

    # =====================================================
    # PREDICT PROBA
    # =====================================================
    def predict_proba(self, df_features: pd.DataFrame):
        X = df_features.drop(columns=["target_future_productive"], errors="ignore")
        X = X.select_dtypes(include=[np.number, bool])
        return self.model.predict_proba(X)[:, 1]

    # =====================================================
    # Automatic threshold tuning
    # =====================================================
    def optimize_threshold(self, X_test, y_test, min_recall=0.6):
        """
        Automatically finds threshold with recall >= min_recall
        """
        probs = self.model.predict_proba(X_test)[:, 1]
        precision, recall, thresholds = precision_recall_curve(y_test, probs)

        df = pd.DataFrame({
            "threshold": thresholds,
            "precision": precision[:-1],
            "recall": recall[:-1]
        })

        candidates = df[df["recall"] >= min_recall]
        if not candidates.empty:
            best = candidates.sort_values("precision", ascending=False).iloc[0]
            self.decision_threshold = best["threshold"]
            print(
                f"[INFO] Optimized threshold = {self.decision_threshold:.3f} "
                f"(precision={best['precision']:.2f}, recall={best['recall']:.2f})"
            )

        return self.decision_threshold
