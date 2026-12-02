from __future__ import annotations
import argparse
from pathlib import Path
from data_io import DataLoader
from pipeline import AlarmFaultPipeline

def parse_args():
    p = argparse.ArgumentParser(description="Alarm→Fault analysis pipeline")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--window-minutes", type=int, default=1)
    p.add_argument("--min-support", type=float, default=0.05)
    p.add_argument("--min-confidence", type=float, default=0.5)
    p.add_argument("--plot", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    alarms_df, states_df, _, _ = DataLoader(args.data_dir).load()
    pipe = AlarmFaultPipeline(
        window_minutes=args.window_minutes,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        show_plots=args.plot,
    )
    pipe.run(alarms_df, states_df, do_plots=args.plot)

if __name__ == "__main__":
    main()