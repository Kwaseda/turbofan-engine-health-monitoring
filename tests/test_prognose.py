from dataclasses import replace

import numpy as np
import pytest
import torch

from engine_health.data import ConditionScaler, make_windows
from engine_health.metrics import rmse
from engine_health.prognose import (
    TARGET_CAP,
    LstmSettings,
    RulLstm,
    asymmetric_loss,
    fit_age,
    fit_linear,
    fit_lstm,
    fit_mean,
    fit_svr,
    summarise,
)

QUICK = LstmSettings(hidden=8, epochs=8, peak_learning_rate=1.5e-2)


@pytest.fixture
def windows(fleet):
    held_out = fleet["engine"].isin([3, 6])
    scaler = ConditionScaler(1).fit(fleet[~held_out])
    return tuple(
        make_windows(scaler.transform(frame), scaler.sensors, 30)
        for frame in (fleet[~held_out], fleet[held_out])
    )


def test_the_summary_finds_level_and_slope():
    line = 3 + 0.5 * np.arange(30)
    summary = summarise(line[None, :, None])
    assert summary[0].tolist() == pytest.approx([3 + 0.5 * 27, 0.5])


def test_every_model_beats_the_mean_on_new_engines(windows):
    train, held_out = windows
    near = held_out.pick(held_out.cycles_left <= TARGET_CAP)
    baseline = rmse(near.cycles_left, fit_mean(train)(near))
    for fit in (fit_age, fit_linear, fit_svr):
        predicted = fit(train)(near)
        assert rmse(near.cycles_left, predicted) < baseline
        assert predicted.min() >= 0


def test_the_lstm_learns_and_repeats_with_the_same_seed(windows):
    train, held_out = windows
    near = held_out.pick(held_out.cycles_left <= TARGET_CAP)
    first = fit_lstm(train, QUICK, seed=1)(near)
    assert rmse(near.cycles_left, first) < rmse(near.cycles_left, fit_mean(train)(near))
    assert np.allclose(first, fit_lstm(train, QUICK, seed=1)(near), atol=1e-3)


def test_nothing_is_random_once_the_lstm_is_trained(windows):
    train, held_out = windows
    predict = fit_lstm(train, replace(QUICK, epochs=1, dropout=0.5), seed=1)
    assert np.array_equal(predict(held_out), predict(held_out))


def test_the_training_target_stops_at_the_cap(windows):
    train, _ = windows
    far = replace(train, cycles_left=train.cycles_left + 10_000)
    assert fit_mean(far)(far).max() == TARGET_CAP
    assert fit_lstm(far, QUICK, seed=0)(far).max() < 2 * TARGET_CAP


def test_the_lstm_has_one_output_per_window():
    assert RulLstm(sensors=4, hidden=8, layers=1, dropout=0.2)(torch.zeros(5, 30, 4)).shape == (5,)


def test_the_late_weight_only_touches_late_predictions():
    truth = torch.tensor([10.0])
    late, early = torch.tensor([12.0]), torch.tensor([8.0])
    assert asymmetric_loss(late, truth, 2.0) == 2 * asymmetric_loss(early, truth, 2.0)
    assert asymmetric_loss(late, truth, 1.0) == asymmetric_loss(early, truth, 1.0)
