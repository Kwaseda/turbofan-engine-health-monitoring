"""How far off the predicted number of remaining cycles is."""

import numpy as np


def rmse(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((predicted - truth) ** 2)))


def mae(truth: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - truth)))


def nasa_score(truth: np.ndarray, predicted: np.ndarray) -> float:
    """The PHM08 score, summed over engines. Lower is better.

    A late prediction (the engine fails sooner than promised) costs more than an early one.
    """
    late_by = predicted - truth
    return float(np.sum(np.where(late_by < 0, np.exp(-late_by / 13), np.exp(late_by / 10)) - 1))


def all_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "rmse": rmse(truth, predicted),
        "mae": mae(truth, predicted),
        "nasa_score": nasa_score(truth, predicted),
    }
