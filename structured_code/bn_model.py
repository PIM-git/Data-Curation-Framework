from __future__ import annotations
import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
from pgmpy.models import BayesianNetwork
from pgmpy.estimators import HillClimbSearch, K2Score, BayesianEstimator

class BayesianFaultModel:
    """Learns a BN over alarms and FAULT and runs inference."""

    @staticmethod
    def prepare_alarm_fault_data(merged_df: pd.DataFrame, alarms_df: pd.DataFrame) -> pd.DataFrame:
        normal = (
            alarms_df[~alarms_df["startEventId"].isin(merged_df["startEventId"])]
            .groupby("startEventId")["alarm_type"].apply(set)
            .reset_index()
        )
        normal["eventID"] = "normal_" + normal["startEventId"].astype(str)
        normal["is_fault"] = False

        fault_tx = merged_df.groupby("eventID")["alarm_type"].apply(set).reset_index()
        fault_tx["is_fault"] = True

        all_tx = pd.concat([fault_tx, normal], ignore_index=True)
        mlb = MultiLabelBinarizer()
        X = pd.DataFrame(mlb.fit_transform(all_tx["alarm_type"]), columns=mlb.classes_)
        X["FAULT"] = all_tx["is_fault"].astype(bool)
        return X

    @staticmethod
    def learn(df_binary: pd.DataFrame, max_indegree: int = 2, max_iter: int = 20) -> BayesianNetwork:
        hc = HillClimbSearch(df_binary)
        best_model = hc.estimate(scoring_method=K2Score(df_binary), max_indegree=max_indegree, max_iter=max_iter)
        model = BayesianNetwork(best_model.edges())
        model.fit(df_binary, estimator=BayesianEstimator, prior_type="BDeu")
        return model