from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Paths:
    data_dir: Path

@dataclass
class MiningParams:
    window_minutes: int = 1
    min_support: float = 0.05
    min_confidence: float = 0.5

@dataclass
class PlotParams:
    show: bool = True
    save_dir: Path | None = None