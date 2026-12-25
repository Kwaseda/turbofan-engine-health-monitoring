import numpy as np
import pytest

from engine_health.metrics import all_metrics, nasa_score


def test_perfect_predictions_score_zero():
    truth = np.array([10.0, 140.0])
    assert all_metrics(truth, truth) == {"rmse": 0, "mae": 0, "nasa_score": 0}


def test_values_worked_out_by_hand():
    metrics = all_metrics(np.array([50.0, 50.0]), np.array([60.0, 37.0]))
    assert metrics["rmse"] == pytest.approx(np.sqrt((100 + 169) / 2))
    assert metrics["mae"] == pytest.approx(11.5)
    assert metrics["nasa_score"] == pytest.approx(2 * (np.e - 1))


def test_late_costs_more_than_early():
    truth = np.array([50.0])
    assert nasa_score(truth, truth + 10) > nasa_score(truth, truth - 10)
