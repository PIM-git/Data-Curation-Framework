from pathlib import Path
import pandas as pd
from eventbased_pre import prepare_alarms_and_states, assign_target_horizon_rowwise
from evaluation import alignment_rate, orphan_ratio
from config import (
    EVENT_PARAMETER_SETS,
    WINDOW_PARAMETER_SETS,
)


#function to iterate through all the filtered files and apply the preprocessing function
def run_all_pre(source_dir, param_pre, states):
    for file in source_dir.glob("*.csv"):
        print(file)
        alarms = pd.read_csv(file)
        alarms_df, state_df = prepare_alarms_and_states(alarms, states)
        for param in param_pre:
            pre_df = assign_target_horizon_rowwise(alarms_df, state_df, window_size=pd.Timedelta(minutes=param.window), horizon=pd.Timedelta(minutes=param.horizon), state_threshold=pd.Timedelta(minutes=param.threshold))
            output_file = source_dir / f"ws{param.window}_h{param.horizon}_t{param.threshold}_{file.stem}.xlsx"
            pre_df.to_excel(output_file, index=False)


def run_all_eval(initial_dir, preprocessed_dir):
    results = []
    output_file = preprocessed_dir/ ("me_results.xlsx")
    for file in initial_dir.glob("*.csv"):
        for pre_file in preprocessed_dir.glob("*.xlsx"):
            # files without "filtered_" in their name used to raise an IndexError
            if "filtered_" not in file.stem or "filtered_" not in pre_file.stem:
                continue
            file_name = file.stem.split("filtered_", 1)[1]
            pre_file_name = pre_file.stem.split("filtered_", 1)[1]

            if file_name == pre_file_name:
                print(file.stem, pre_file.stem)
                df_file = pd.read_csv(file)
                df_pre_file = pd.read_excel(pre_file)
                alignment_results = alignment_rate(df_file, df_pre_file)
                orphan_results = orphan_ratio(df_file, df_pre_file)
                results.append({
                    "original_file": file.stem,
                    "preprocessed_file": pre_file.stem,
                    "alignment_rate": alignment_results,
                    "orphan_ratio": orphan_results,
                })

    results_df = pd.DataFrame(results)
    results_df.to_excel(output_file, index=False)

    return results_df