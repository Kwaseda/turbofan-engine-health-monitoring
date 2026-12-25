import numpy as np
import pytest

from engine_health.data import (
    MIN_HISTORY,
    ConditionScaler,
    load_test,
    load_train,
    make_windows,
)


def test_training_engines_end_at_failure(data_folder):
    last = load_train(data_folder, "FD001").groupby("engine")["cycles_left"].last()
    assert last.tolist() == [0, 0]


def test_test_truth_belongs_to_its_engine_and_is_not_capped(data_folder):
    test = load_test(data_folder, "FD001")
    assert test.groupby("engine")["cycles_left"].last().to_dict() == {1: 20, 2: 140, 3: 70}
    assert test["cycles_left"].max() == 140 + 39


def test_a_missing_engine_is_an_error(data_folder):
    (data_folder / "RUL_FD001.txt").write_text("20\n140\n")
    with pytest.raises(ValueError, match="do not match"):
        load_test(data_folder, "FD001")


def test_scaling_removes_the_operating_condition(six_condition_fleet):
    healthy = six_condition_fleet[six_condition_fleet["cycles_left"] > 120]
    scaled = ConditionScaler(6).fit(healthy).transform(healthy)
    assert scaled["sensor_2"].std() == pytest.approx(1, abs=0.02)
    assert healthy["sensor_2"].std() > 50


def test_sensors_that_never_change_are_dropped(six_condition_fleet):
    scaler = ConditionScaler(6).fit(six_condition_fleet)
    assert six_condition_fleet["sensor_1"].nunique() == 6
    assert "sensor_1" not in scaler.sensors
    assert len(scaler.sensors) == 20
    assert np.isfinite(scaler.transform(six_condition_fleet)[scaler.sensors]).all(axis=None)


def test_the_window_that_ends_at_failure_is_there(fleet):
    windows = make_windows(fleet, ["sensor_2"], length=30)
    lives = fleet.groupby("engine").size()
    assert len(windows.engine) == (lives - MIN_HISTORY + 1).sum()
    last = windows.last_per_engine()
    assert last.engine.tolist() == lives.index.tolist()
    assert last.cycles_left.tolist() == [0] * len(lives)
    expected = fleet.loc[fleet["engine"] == 1, "sensor_2"].to_numpy()[-30:]
    assert last.values[0, :, 0] == pytest.approx(expected, rel=1e-6)


def test_short_engines_still_get_one_window(data_folder):
    test = load_test(data_folder, "FD001")
    windows = make_windows(test, ["sensor_2"], length=30)
    short = windows.values[windows.engine == 3]
    assert short.shape == (1, 30, 1)
    assert (short[0, :18, 0] == short[0, 18, 0]).all()
    assert windows.last_per_engine().cycles_left.tolist() == [20, 140, 70]


def test_the_first_window_ends_at_the_same_cycle_whatever_the_length(fleet):
    for length in (10, 30, 80):
        windows = make_windows(fleet[fleet["engine"] == 1], ["sensor_2"], length)
        first = MIN_HISTORY if length >= MIN_HISTORY else length
        assert windows.cycle[0] == first
        assert windows.cycle[-1] == 150
        assert windows.values.shape[1] == length


def test_a_sensor_that_is_constant_in_one_condition_is_dropped(six_condition_fleet):
    first = six_condition_fleet["setting_1"] < 5
    six_condition_fleet.loc[first, "sensor_4"] = 7.0
    assert "sensor_4" not in ConditionScaler(6).fit(six_condition_fleet).sensors
