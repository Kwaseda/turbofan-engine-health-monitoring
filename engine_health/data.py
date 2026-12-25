"""Load C-MAPSS, scale it per operating condition and cut it into windows."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SETTINGS = ["setting_1", "setting_2", "setting_3"]
SENSORS = [f"sensor_{number}" for number in range(1, 22)]
CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}
MIN_HISTORY = 20  # cycles an engine has flown before the first prediction


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    frame.columns = ["engine", "cycle", *SETTINGS, *SENSORS]
    return frame.sort_values(["engine", "cycle"], ignore_index=True)


def load_train(folder: Path, subset: str) -> pd.DataFrame:
    """Training engines, which all run until they fail, with the cycles left at every row."""
    frame = _read(folder / f"train_{subset}.txt")
    frame["cycles_left"] = frame.groupby("engine")["cycle"].transform("max") - frame["cycle"]
    return frame


def load_test(folder: Path, subset: str) -> pd.DataFrame:
    """Test engines, which stop before failure. Line n of the RUL file belongs to engine n."""
    frame = _read(folder / f"test_{subset}.txt")
    left_at_end = pd.read_csv(folder / f"RUL_{subset}.txt", header=None)[0]
    left_at_end.index = left_at_end.index + 1
    engines = frame["engine"].unique()
    if set(engines) != set(left_at_end.index):
        raise ValueError(f"{subset}: the test engines and the RUL file do not match")
    last_cycle = frame.groupby("engine")["cycle"].transform("max")
    frame["cycles_left"] = frame["engine"].map(left_at_end) + last_cycle - frame["cycle"]
    return frame


@dataclass
class ConditionScaler:
    """Turn each sensor into standard deviations from its mean in the same operating condition."""

    conditions: int

    def fit(self, frame: pd.DataFrame) -> "ConditionScaler":
        self.groups = KMeans(self.conditions, n_init=10, random_state=0).fit(
            frame[SETTINGS].to_numpy()
        )
        by_condition = frame[SENSORS].groupby(self.groups.labels_)
        varies = (by_condition.nunique() > 1).all()
        self.sensors = [name for name in SENSORS if varies[name]]
        self.mean = by_condition.mean()[self.sensors].to_numpy()
        self.std = by_condition.std()[self.sensors].to_numpy()
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        condition = self.groups.predict(frame[SETTINGS].to_numpy())
        scaled = (frame[self.sensors].to_numpy() - self.mean[condition]) / self.std[condition]
        kept = [name for name in ("engine", "cycle", "cycles_left") if name in frame]
        return frame[kept].join(pd.DataFrame(scaled, frame.index, self.sensors))


@dataclass
class Windows:
    """One row per window. Engine, cycle and cycles_left describe the window's last cycle."""

    values: np.ndarray  # (windows, length, sensors)
    engine: np.ndarray
    cycle: np.ndarray
    cycles_left: np.ndarray
    fault: np.ndarray | None = None  # (windows, 2), only for the test of whether it helps

    def pick(self, rows: np.ndarray) -> "Windows":
        fault = None if self.fault is None else self.fault[rows]
        return Windows(
            self.values[rows], self.engine[rows], self.cycle[rows], self.cycles_left[rows], fault
        )

    def last_per_engine(self) -> "Windows":
        """Keep each engine's final window, the only one the benchmark scores."""
        return self.pick(np.append(self.engine[1:] != self.engine[:-1], True))


def make_windows(scaled: pd.DataFrame, sensors: list[str], length: int) -> Windows:
    """Cut every engine into windows that move one cycle at a time.

    The first window ends at cycle 20, or at the last cycle of an even shorter engine. Windows that
    reach back before the first cycle are filled with the first reading, in training as in testing.
    """
    values, rows = [], []
    for _, engine in scaled.groupby("engine", sort=True):
        readings = engine[sensors].to_numpy(dtype=np.float32)
        missing = max(0, length - min(len(readings), MIN_HISTORY))
        readings = np.concatenate([np.repeat(readings[:1], missing, axis=0), readings])
        views = np.lib.stride_tricks.sliding_window_view(readings, length, axis=0)
        values.append(views.transpose(0, 2, 1))
        rows.append(engine[["engine", "cycle", "cycles_left"]].iloc[-len(views) :])
    ends = pd.concat(rows)
    return Windows(
        np.concatenate(values),
        ends["engine"].to_numpy(),
        ends["cycle"].to_numpy(),
        ends["cycles_left"].to_numpy(),
    )
