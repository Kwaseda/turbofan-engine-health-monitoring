import numpy as np
import pandas as pd
import pytest

from engine_health.detect import (
    BASELINE,
    IN_A_ROW,
    SMOOTH,
    AlarmReport,
    alarm_rows,
    drift,
    drift_size,
    fit_age,
    fit_limit,
    fit_scaler,
)


@pytest.fixture
def drifted(fleet):
    scaler = fit_scaler(fleet, conditions=1)
    return drift(fleet, scaler), scaler


def test_drift_starts_near_zero_and_grows(drifted):
    frame, scaler = drifted
    size = drift_size(frame, scaler.sensors)
    young = size[frame["cycle"] < 60]
    assert young.max() < 1
    assert size[frame["cycles_left"] == 0].min() > 3


def test_no_drift_before_there_is_enough_history(drifted):
    frame, scaler = drifted
    assert frame["cycle"].min() == BASELINE + SMOOTH
    assert frame[scaler.sensors].notna().all(axis=None)


def test_the_alarm_does_not_know_the_future(fleet, drifted):
    frame, scaler = drifted
    alarms = alarm_rows(frame, scaler.sensors, limit=1.0)
    for engine, alarm in alarms.iterrows():
        until_alarm = fleet[(fleet["engine"] == engine) & (fleet["cycle"] <= alarm["cycle"])]
        again = alarm_rows(drift(until_alarm, scaler), scaler.sensors, limit=1.0)
        assert again.loc[engine, "cycle"] == alarm["cycle"]


def test_a_healthy_engine_that_changes_condition_raises_no_alarm(six_condition_fleet):
    scaler = fit_scaler(six_condition_fleet, conditions=6)
    healthy = six_condition_fleet[six_condition_fleet["cycles_left"] > 110]
    assert healthy["sensor_2"].std() > 50
    assert alarm_rows(drift(healthy, scaler), scaler.sensors, limit=1.0).empty


def test_the_alarm_needs_several_cycles_in_a_row():
    values = [0, 9, 9, 9, 9, 0] + [9] * IN_A_ROW + [9]
    frame = pd.DataFrame({"engine": 1, "cycle": np.arange(1, len(values) + 1), "x": values})
    assert alarm_rows(frame, ["x"], limit=5)["cycle"].tolist() == [6 + IN_A_ROW]


def test_a_streak_does_not_carry_over_to_the_next_engine():
    frame = pd.DataFrame({"engine": [1] * 4 + [2] * 4, "cycle": [1, 2, 3, 4] * 2, "x": 9.0})
    assert alarm_rows(frame, ["x"], limit=5).empty


def test_the_limit_keeps_to_the_budget(drifted):
    frame, scaler = drifted
    limit = fit_limit(frame, scaler.sensors)
    assert (alarm_rows(frame, scaler.sensors, limit)["cycles_left"] > 125).sum() == 0
    lower = alarm_rows(frame, scaler.sensors, limit - 0.02)
    assert limit == pytest.approx(0.2) or (lower["cycles_left"] > 125).any()


def test_the_age_baseline_keeps_to_the_same_budget():
    lives = pd.Series(range(130, 330, 2))
    age = fit_age(lives)
    assert (lives - age > 125).mean() <= 0.05
    assert (lives - (age - 1) > 125).mean() > 0.05


def test_an_engine_without_an_alarm_counts_as_missed():
    report = AlarmReport(pd.Series([150.0, 60.0, 10.0, np.nan])).summary()
    assert report["engines"] == 4
    assert report["too_early"] == 1
    assert report["enough_notice"] == 1
    assert report["too_late"] == 1
    assert report["no_alarm"] == 1


def test_an_engine_without_an_alarm_counts_as_zero_warning():
    report = AlarmReport(pd.Series([80.0, 60.0, np.nan, np.nan, np.nan])).summary()
    assert report["median_cycles_left"] == 0
    assert report["tenth_percentile"] == 0


def test_a_stricter_idea_of_early_needs_a_higher_limit(drifted):
    frame, scaler = drifted
    limits = [fit_limit(frame, scaler.sensors, early) for early in (150, 60, 30)]
    assert limits == sorted(limits)
    assert limits[0] < limits[-1]


def test_exactly_at_the_border_is_not_early():
    report = AlarmReport(pd.Series([125.0, 126.0, 30.0, 29.0])).summary()
    assert [report[k] for k in ("too_early", "enough_notice", "too_late")] == [1, 2, 1]
