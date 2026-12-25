"""How long is left? Models that turn a window of readings into remaining cycles."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from torch import nn

from engine_health.data import Windows

# A healthy engine looks the same with 150 or 250 cycles left, so the training target stops here.
# The truth that predictions are scored against is never capped.
TARGET_CAP = 125
WINDOW = 60  # cycles a model looks back

Predictor = Callable[[Windows], np.ndarray]


def summarise(values: np.ndarray) -> np.ndarray:
    """Per sensor: the mean of the last five cycles, and the slope over the whole window."""
    time = np.arange(values.shape[1]) - (values.shape[1] - 1) / 2
    slope = np.einsum("t,wts->ws", time, values) / np.sum(time**2)
    return np.concatenate([values[:, -5:].mean(axis=1), slope], axis=1)


def _summary(windows: Windows) -> np.ndarray:
    summary = summarise(windows.values)
    return summary if windows.fault is None else np.hstack([summary, windows.fault])


def _age(windows: Windows) -> np.ndarray:
    return windows.cycle[:, None]


def _fit_sklearn(model, train: Windows, features=_summary, every: int = 1) -> Predictor:
    target = np.minimum(train.cycles_left, TARGET_CAP)
    model.fit(features(train)[::every], target[::every])
    return lambda windows: np.maximum(model.predict(features(windows)), 0)


def fit_mean(train: Windows) -> Predictor:
    """Always answers the average. Anything useful has to beat this."""
    return _fit_sklearn(DummyRegressor(), train)


def fit_age(train: Windows) -> Predictor:
    """Looks only at how many cycles the engine has flown, and at no sensor."""
    return _fit_sklearn(LinearRegression(), train, _age)


def fit_linear(train: Windows) -> Predictor:
    return _fit_sklearn(make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))), train)


def fit_svr(train: Windows, c: float = 30, epsilon: float = 5) -> Predictor:
    """Uses every fifth window: neighbours are nearly equal, and SVR gets slow with many rows."""
    return _fit_sklearn(make_pipeline(StandardScaler(), SVR(C=c, epsilon=epsilon)), train, every=5)


class RulLstm(nn.Module):
    def __init__(self, sensors: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            sensors, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.head(self.lstm(values)[0][:, -1]).squeeze(1)


def asymmetric_loss(
    predicted: torch.Tensor, truth: torch.Tensor, late_weight: float
) -> torch.Tensor:
    """Squared error in which a late prediction (too many cycles promised) weighs more."""
    late_by = predicted - truth
    weight = torch.where(late_by > 0, late_weight, 1.0)
    return (weight * late_by**2).mean()


@dataclass(frozen=True)
class LstmSettings:
    hidden: int = 32
    layers: int = 1
    dropout: float = 0.2
    peak_learning_rate: float = 3e-3  # rises to this, then falls to almost zero
    batch: int = 256
    epochs: int = 20
    late_weight: float = 1.0


def fit_lstm(
    train: Windows,
    settings: LstmSettings,
    seed: int,
) -> Predictor:
    """Train for a fixed number of epochs. The number was chosen on held-out training engines."""
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    values = torch.as_tensor(train.values, device=device)
    target = np.minimum(train.cycles_left, TARGET_CAP) / TARGET_CAP
    target = torch.as_tensor(target, dtype=torch.float32, device=device)
    model = RulLstm(values.shape[2], settings.hidden, settings.layers, settings.dropout).to(device)

    def predict(windows: Windows) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            parts = torch.as_tensor(windows.values, device=device).split(4096)
            scaled = torch.cat([model(part) for part in parts])
        return np.maximum(scaled.cpu().numpy().astype(float) * TARGET_CAP, 0)

    optimiser = torch.optim.Adam(model.parameters(), lr=settings.peak_learning_rate)
    steps = settings.epochs * -(-len(values) // settings.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, settings.peak_learning_rate, total_steps=steps
    )
    for _ in range(settings.epochs):
        model.train()
        for rows in torch.randperm(len(values), device=device).split(settings.batch):
            loss = asymmetric_loss(model(values[rows]), target[rows], settings.late_weight)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
    return predict
