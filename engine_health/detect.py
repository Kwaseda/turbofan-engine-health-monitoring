"""Is something wrong? Compare each engine with its own start and raise an alarm when it drifts."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engine_health.data import ConditionScaler

BASELINE = 30  # the first cycles of an engine are taken as its own normal
SMOOTH = 10  # drift is averaged over this many cycles
IN_A_ROW = 5  # cycles above the limit before the alarm goes off
EARLY = 125  # an alarm with more cycles left than this counts as too early
BUDGET = 0.05  # share of engines that may get an alarm that is too early
NOTICE = 30  # cycles needed to plan a repair; fixed before any result was seen


def fit_scaler(train: pd.DataFrame, conditions: int) -> ConditionScaler:
    """One unit is the normal spread of a sensor early in life, in the same operating condition."""
    return ConditionScaler(conditions).fit(train[train["cycle"] <= BASELINE])


def drift(frame: pd.DataFrame, scaler: ConditionScaler) -> pd.DataFrame:
    """How far each sensor has moved from the engine's own start, using past cycles only.

    The first cycles have no value yet: the baseline and the average have to fill up first.
    """
    scaled = scaler.transform(frame)
    names = scaler.sensors
    start = scaled[scaled["cycle"] <= BASELINE].groupby("engine")[names].mean()
    moved = scaled[names] - start.loc[scaled["engine"]].to_numpy()
    average = moved.groupby(scaled["engine"]).rolling(SMOOTH).mean().droplevel(0)
    result = scaled.drop(columns=names).join(average)
    return result[result["cycle"] >= BASELINE + SMOOTH]


def drift_size(drifted: pd.DataFrame, sensors: list[str]) -> pd.Series:
    """One number per cycle: the root mean square over all sensors, whatever their direction."""
    return np.sqrt((drifted[sensors] ** 2).mean(axis=1))


def alarm_rows(drifted: pd.DataFrame, sensors: list[str], limit: float) -> pd.DataFrame:
    """The row at which each engine's alarm goes off. Engines without an alarm are left out."""
    above = (drift_size(drifted, sensors) > limit).astype(int)
    streak = above.groupby(drifted["engine"]).rolling(IN_A_ROW).sum().droplevel(0)
    return drifted[streak == IN_A_ROW].groupby("engine").head(1).set_index("engine")


def fit_limit(drifted: pd.DataFrame, sensors: list[str], early: int = EARLY) -> float:
    """The lowest limit that keeps alarms that are too early within the budget."""
    engines = drifted["engine"].nunique()
    for limit in np.arange(0.2, 10, 0.02):
        alarms = alarm_rows(drifted, sensors, limit)
        if (alarms["cycles_left"] > early).sum() / engines <= BUDGET:
            return float(limit)
    raise ValueError("No limit meets the budget")


def fit_age(lives: pd.Series, early: int = EARLY) -> int:
    """The baseline: an alarm for every engine at the same age, with the same budget."""
    for age in range(1, int(lives.max()) + 1):
        if (lives - age > early).mean() <= BUDGET:
            return age
    raise ValueError("No age meets the budget")


@dataclass
class AlarmReport:
    """What the alarms were worth, one value per engine. No alarm before failure is missing.

    A missing alarm counts as 0 cycles of warning in the median and the tenth percentile.
    """

    cycles_left: pd.Series

    def summary(self, early: int = EARLY) -> dict[str, float]:
        left = self.cycles_left
        return {
            "engines": len(left),
            "too_early": int((left > early).sum()),
            "enough_notice": int(((left >= NOTICE) & (left <= early)).sum()),
            "too_late": int((left < NOTICE).sum()),
            "no_alarm": int(left.isna().sum()),
            "median_cycles_left": float(left.fillna(0).median()),
            "tenth_percentile": float(left.fillna(0).quantile(0.1)),
        }
