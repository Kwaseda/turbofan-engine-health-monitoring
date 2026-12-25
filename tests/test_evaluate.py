"""The scores themselves. Spies record what every model and rule gets to see."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_fleet

from engine_health import detect, diagnose, evaluate, prognose
from engine_health.data import ConditionScaler, Windows, load_test, load_train, make_windows
from engine_health.evaluate import (
    CUTS,
    apply_range,
    cut_metrics,
    error_range,
    folds,
    paired_change,
    random_cuts,
    score_detection,
    score_diagnosis,
    score_knowing_the_fault,
    score_leaky_split,
    score_prediction,
    score_test,
)
from engine_health.metrics import nasa_score, rmse


@pytest.fixture
def two_faults():
    fan = make_fleet([230, 240, 250, 260, 270], seed=5, fan=True)
    fan["engine"] += 5
    return pd.concat([make_fleet([150, 180, 200, 210, 170]), fan], ignore_index=True)


@pytest.fixture
def seen_by_svr(monkeypatch):
    """Replace the SVR by a model that answers 50 and remembers its input."""
    calls = []

    def fit(train):
        def predict(windows):
            calls.append((train, windows))
            return np.full(len(windows.engine), 50.0)

        return predict

    monkeypatch.setattr(prognose, "fit_svr", fit)
    monkeypatch.setitem(evaluate.SIMPLE_MODELS, "svr", fit)
    return calls


def test_every_engine_is_held_out_once_and_never_on_both_sides(fleet):
    seen = []
    for fitted, held_out in folds(fleet):
        assert not set(fitted["engine"]) & set(held_out["engine"])
        assert len(fitted) + len(held_out) == len(fleet)
        seen += held_out["engine"].unique().tolist()
    assert sorted(seen) == sorted(fleet["engine"].unique())


def test_the_model_sees_only_the_other_engines_scaled_without_the_held_out_ones(fleet, seen_by_svr):
    score_prediction(fleet, "FD001", ["svr"])
    assert len(seen_by_svr) == 5
    for (known, new), (fitted, held_out) in zip(seen_by_svr, folds(fleet), strict=True):
        assert set(known.engine) == set(fitted["engine"])
        assert set(new.engine) == set(held_out["engine"])
        scaler = ConditionScaler(1).fit(fitted)
        expected = make_windows(scaler.transform(fitted), scaler.sensors, prognose.WINDOW)
        assert np.array_equal(known.values, expected.values)


def test_cuts_cover_the_whole_life_and_weigh_engines_equally(fleet):
    windows = make_windows(fleet, ["sensor_2"], 30)
    cuts = random_cuts(windows)
    assert np.unique(cuts.engine, return_counts=True)[1].tolist() == [CUTS] * 8
    assert cuts.cycles_left.max() > 150
    assert cuts.cycles_left.min() < 20


def test_errors_within_the_cap_are_kept_apart():
    truth, predicted = np.array([20.0, 100.0, 225.0]), np.array([30.0, 90.0, 125.0])
    metrics = cut_metrics(truth, predicted)
    assert metrics["rmse_within_cap"] == pytest.approx(10)
    assert metrics["rmse_whole_life"] == pytest.approx(np.sqrt((100 + 100 + 10_000) / 3))
    assert metrics["nasa_per_cut_within_cap"] == pytest.approx(
        nasa_score(truth[:2], predicted[:2]) / 2
    )


def test_the_limit_comes_from_the_other_engines(fleet):
    result = score_detection(fleet, "FD001")["125"]
    expected = []
    for fitted, _ in folds(fleet):
        scaler = detect.fit_scaler(fitted, 1)
        expected.append(round(detect.fit_limit(detect.drift(fitted, scaler), scaler.sensors), 2))
    assert result["limits"] == expected
    assert len(set(expected)) > 1
    assert result["drift"]["engines"] == 8
    assert result["drift"]["no_alarm"] == 0


def test_an_engine_that_fails_before_the_fixed_age_gets_no_alarm():
    fleet = make_fleet([140, 300, 310, 320, 330])
    same_age = score_detection(fleet, "FD001")["125"]["same_age"]
    assert same_age["no_alarm"] == 1


def test_diagnosis_agrees_on_a_clear_fleet(two_faults, monkeypatch):
    seen, limits = [], []
    original = diagnose.NearestGroup.fit
    original_limit = detect.fit_limit

    def spy(self, drifted, sensors, groups):
        seen.append(set(drifted["engine"]))
        return original(self, drifted, sensors, groups)

    def spy_limit(drifted, sensors):
        limits.append(set(drifted["engine"]))
        return original_limit(drifted, sensors)

    monkeypatch.setattr(diagnose.NearestGroup, "fit", spy)
    monkeypatch.setattr(detect, "fit_limit", spy_limit)
    result = score_diagnosis(two_faults, make_fleet([160, 190], seed=8), "FD003")
    assert result["group_sizes"] == {"compressor": 5, "fan": 5}
    assert result["by_cycles_left"]["bypass_ratio"]["0"]["agree"] == 10
    assert result["one_fault_subset"]["engines"] == 2
    assert "fan" not in result["one_fault_subset"]
    others = [set(fitted["engine"]) for fitted, _ in folds(two_faults)]
    assert seen == others
    assert limits == [*others, set(two_faults["engine"])]


def test_the_model_is_told_only_what_was_known_at_that_cycle(two_faults, seen_by_svr):
    score_knowing_the_fault(two_faults, "FD003")
    assert max(new.cycles_left.max() for _, new in seen_by_svr) <= prognose.TARGET_CAP
    for not_told, called, best in zip(*[iter(seen_by_svr)] * 3, strict=True):
        assert not_told[0].fault is None
        for windows in called:
            young = windows.cycle < detect.BASELINE + detect.SMOOTH
            assert windows.fault[young].sum() == 0
        assert called[0].fault[called[0].cycles_left == 0].sum() == len(set(called[0].engine))
        for windows in best:
            is_fan = windows.engine > 5
            assert np.array_equal(windows.fault, np.column_stack([~is_fan, is_fan]))


def test_a_better_model_shows_as_a_drop():
    table = pd.DataFrame({"engine": [1, 1, 2, 3], "truth": [10.0, 20.0, 30.0, 40.0]})
    table["a"], table["b"] = table["truth"] + 5, table["truth"] - 2
    change = paired_change(table, "a", "b")
    assert [change["change"], change["low"], change["high"]] == pytest.approx([-3, -3, -3])


def test_the_range_keeps_low_and_high_apart():
    predicted = np.full(1001, 60.0)
    truth = predicted + np.linspace(-10, 40, 1001)
    ranges = error_range(truth, predicted)
    assert ranges[1] == pytest.approx([-5, 35])
    low, high = apply_range(np.array([60.0, 2.0]), ranges)
    assert low.tolist() == pytest.approx([55, 0])
    assert high.tolist() == pytest.approx([95, 37])


def test_a_random_split_shares_engines_and_the_real_split_does_not(fleet, seen_by_svr):
    score_leaky_split(fleet, "FD001")
    known, new = seen_by_svr[0]
    assert set(known.engine) == set(new.engine)
    pairs = set(zip(known.engine, known.cycle, strict=True))
    assert not pairs & set(zip(new.engine, new.cycle, strict=True))


def test_the_lstm_is_scored_over_several_seeds(fleet, data_folder, monkeypatch):
    def fit(train, settings, seed):
        return lambda windows: np.full(len(windows.engine), 50.0 + 30 * seed)

    monkeypatch.setattr(prognose, "fit_lstm", fit)
    result = score_prediction(fleet, "FD001", ["lstm"])["lstm"]
    assert len(set(result["seeds"])) == 3
    assert result["rmse_within_cap"] == pytest.approx(np.mean(result["seeds"]))
    assert result["range"][1] != result["range"][2]  # seed 0 says 50, seed 2 says 110
    test = score_test(data_folder, "FD001", [[0, 0]] * 3, "lstm", ["lstm"])["models"]["lstm"]
    assert len(set(test["rmse_by_seed"])) == 5


def test_the_test_score_is_one_uncapped_prediction_per_engine(data_folder, seen_by_svr):
    ranges = [[-10, 10], [-10, 100], [-10, 100]]
    result = score_test(data_folder, "FD001", ranges, "svr", ["mean", "svr"])
    known, last = seen_by_svr[0]
    assert set(known.engine) == set(load_train(data_folder, "FD001")["engine"])
    assert len(known.engine) > 200
    assert last.engine.tolist() == [1, 2, 3]
    final, scores = result["final"], result["models"]["svr"]
    assert final["truth"] == [20, 140, 70]
    assert final["predicted"] == [50, 50, 50]
    assert scores["rmse"] == pytest.approx(np.sqrt((30**2 + 90**2 + 20**2) / 3))
    assert scores["rmse_capped_truth"] == pytest.approx(np.sqrt((30**2 + 75**2 + 20**2) / 3))
    assert scores["nasa_score_sum"] == pytest.approx(
        nasa_score(np.array([20, 140, 70]), np.full(3, 50.0))
    )
    assert (final["engines_beyond_cap"], final["inside_range"]) == (1, 2)
    assert final["rmse_beyond_cap"] == pytest.approx(90)
    assert final["rmse_within_cap"] == pytest.approx(np.sqrt((30**2 + 20**2) / 2))
    every = make_windows(load_test(data_folder, "FD001"), ["sensor_2"], prognose.WINDOW)
    capped = np.minimum(every.cycles_left, 125)
    assert final["rmse_first_version_way"] == pytest.approx(rmse(capped, np.full(len(capped), 50)))


def test_windows_keep_their_fault_when_picked():
    windows = Windows(*[np.arange(3)] * 4, fault=np.eye(3))
    assert windows.pick(np.array([2])).fault.tolist() == [[0, 0, 1]]
