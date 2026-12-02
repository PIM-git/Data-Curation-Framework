import pandas as pd
import openpyxl
import ast
import numpy as np
import re
from datetime import timedelta
from collections import Counter
from math import log2
from scipy.stats import entropy
from eventbased_pre import eventbased_target_horizon, prepare_alarms_and_states
from preprocessing import Preprocessor



def compute_entropy(alarms, base=2, normalize=False):
    """Shannon entropy of the alarm distribution.

    base:      2 -> bits (default), np.e -> nats, 10 -> hartleys
    normalize: if True, divide by log(number of alarm types) -> value in [0, 1],
               independent of the base
    """
    if len(alarms) == 0:
        return 0.0

    counts = np.array(list(Counter(alarms).values()), dtype=float)
    p = counts / counts.sum()
    H = -np.sum(p * np.log(p)) / np.log(base)

    if normalize:
        k = len(counts)
        H = H / (np.log(k) / np.log(base)) if k > 1 else 0.0

    return float(H + 0.0)



def entropy_reduction(raw_afile, filtered_afile, column_raw:str, column_filtered:str):
    H_before = entropy(np.bincount(raw_afile[column_raw]), base=2)
    H_after  = entropy(np.bincount(filtered_afile[column_filtered]), base=2)

    reduction = H_before - H_after
    reduction_pct = 100 * reduction / H_before

    return H_before,  H_after, reduction_pct #reduction



def build_keys(df):
    df = df.copy()
    df["startTimestamp"] = (
        pd.to_datetime(
            df["startTimestamp"],
            format="mixed",
            errors="coerce"
        )
        .dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    )
    return set(
        zip(
            df["startTimestamp"],
            df["alarm_type"],
            df["target_state"]
        )
    )


def alignment_rate(raw_afile, preprocessed_afile):
    raw_set = build_keys(raw_afile)
    #for i, item in enumerate(raw_set):
        #print(item)
        #if i == 4:
            #break
    preprocessed_set = build_keys(preprocessed_afile)

    aligned_count = raw_set.intersection(preprocessed_set)
   
    asr = len(aligned_count) / len(raw_set) * 100

    return round(asr, 2)




def orphan_ratio(raw_afile, preprocessed_afile):
    raw_set = build_keys(raw_afile)
    preprocessed_set = build_keys(preprocessed_afile)
    aligned_count = raw_set.intersection(preprocessed_set)

    orphan_alarms = len(raw_set) - len(aligned_count)
    print(orphan_alarms)
    oar = orphan_alarms / len(raw_set) * 100

    return round(oar, 2)


