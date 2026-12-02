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


@dataclass(frozen=True)
class EventParams:
    horizon: float          # minutes
    threshold: float      # minutes


@dataclass(frozen=True)
class WindowParams:
    window: float           # minutes
    horizon: float          # minutes
    threshold: float      # minutes



EVENT_PARAMETER_SETS = [
    EventParams(horizon=10, threshold=5),
    EventParams(horizon=15, threshold=7.5),
]

WINDOW_PARAMETER_SETS = [
    WindowParams(window=20, horizon=10, threshold=5),
    WindowParams(window=20, horizon=15, threshold=7.5),
    WindowParams(window=30, horizon=10, threshold=5),
]