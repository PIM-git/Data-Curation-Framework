from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
from preprocessing import Preprocessor
from fault_linker import FaultLinker
from metrics import AlarmMetrics
from patterns import PatternMiner
from sequence_mining import SequenceMiner
from viz import Visualizer

@dataclass
class PipelineOutputs:
    alarms_df: pd.DataFrame
    states_df: pd.DataFrame
    merged_df: pd.DataFrame
    summary: pd.DataFrame
    seq_results: pd.DataFrame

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
        merged_df, total_failures = self.linker.link(alarms_df, states_df)
        summary = self.metrics.summarize(merged_df, alarms_df, total_failures)
        
        sequences = merged_df.groupby("eventID")["alarm_type"].apply(lambda s: list(s.sort_values())).tolist()
        seq_results = self.seqs.mine(merged_df)
        seq_results = self.seqs.add_support_pct(seq_results, total_sequences=len(sequences))
        if do_plots:
            self.viz.top_alarms(summary)
            #self.viz.precision_recall(summary)
            #self.viz.top_sequences_by_pf(seq_results)
            #self.viz.support_vs_pf(seq_results)
        return PipelineOutputs(alarms_df, states_df, merged_df, summary, seq_results)