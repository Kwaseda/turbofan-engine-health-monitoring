"""Which fault is it? One sensor tells the two faults apart, and earlier than clustering does."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from engine_health.detect import BASELINE, SMOOTH

COMPRESSOR, FAN, UNDECIDED = "compressor", "fan", "undecided"
# The bypass ratio: air that flows around the engine core, against air that goes through it.
BYPASS_RATIO = "sensor_15"
# Drift is an average of 10 cycles minus an average of 30, so noise alone has this spread.
NOISE = float(np.sqrt(1 / SMOOTH + 1 / BASELINE))


def _at_failure(drifted: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    return drifted.groupby("engine").tail(1).set_index("engine")[sensors]


def end_of_life_groups(drifted: pd.DataFrame, sensors: list[str]) -> pd.Series:
    """Split engines into two groups by how all their sensors have moved at failure.

    NASA says FD003 and FD004 hold two kinds of fault, but not which engine has which. The names are
    inferred: the bypass ratio rises in FD001 and FD002, which hold compressor faults only, so the
    group in which it rises is called compressor.
    """
    last = _at_failure(drifted, sensors)
    group = KMeans(2, n_init=10, random_state=0).fit_predict(last / last.std())
    rises = last[BYPASS_RATIO].groupby(group).mean()
    return pd.Series(np.where(group == rises.idxmax(), COMPRESSOR, FAN), last.index)


def by_bypass_ratio(rows: pd.DataFrame) -> pd.Series:
    """Up means compressor, down means fan, and a move within two noise widths means undecided."""
    move = rows[BYPASS_RATIO]
    answer = np.where(move > 0, COMPRESSOR, FAN)
    return pd.Series(np.where(move.abs() < 2 * NOISE, UNDECIDED, answer), rows.index)


class NearestGroup:
    """The obvious alternative: which group's average drift at failure is closest?

    It goes wrong early in life. All engines have moved little by then, and the compressor group
    lies nearest to zero, so every young engine looks like a compressor fault.
    """

    def fit(self, drifted: pd.DataFrame, sensors: list[str], groups: pd.Series) -> "NearestGroup":
        last = _at_failure(drifted, sensors)
        self.spread = last.std()
        self.centres = (last / self.spread).groupby(groups).mean()
        return self

    def predict(self, rows: pd.DataFrame) -> pd.Series:
        scaled = (rows[self.spread.index] / self.spread).to_numpy()
        distance = np.linalg.norm(scaled[:, None] - self.centres.to_numpy(), axis=2)
        return pd.Series(self.centres.index.to_numpy()[distance.argmin(axis=1)], rows.index)


def agreement(answers: pd.Series, groups: pd.Series) -> dict[str, int]:
    """Counts against the end-of-life groups. This is not accuracy: nobody labelled the engines."""
    truth = groups.loc[answers.index]
    agrees = answers == truth
    return {
        "engines": len(answers),
        "agree": int(agrees.sum()),
        "undecided": int((answers == UNDECIDED).sum()),
        "disagree": int((~agrees & (answers != UNDECIDED)).sum()),
        "compressor": int((truth == COMPRESSOR).sum()),
        "compressor_agree": int(agrees[truth == COMPRESSOR].sum()),
        "fan": int((truth == FAN).sum()),
        "fan_agree": int(agrees[truth == FAN].sum()),
    }
