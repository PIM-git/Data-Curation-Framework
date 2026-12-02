from __future__ import annotations
from pathlib import Path
import pandas as pd

class DataLoader:
    """Load the four CSVs from the given data directory."""
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    def load(self):
        alarms = pd.read_csv(self.data_dir / "Alarms_F4420_Sema3_2025-07-21.csv")
        states = pd.read_csv(self.data_dir / "States_F4420_Sema3_2025-07-21.csv")
        qty = pd.read_csv(self.data_dir / "Qty_F4420_Sema3_2025-07-22.csv")
        measurements = pd.read_csv(self.data_dir / "MeasurementData_F4420_Sema3_202507-22.csv")
        return alarms, states, qty, measurements




