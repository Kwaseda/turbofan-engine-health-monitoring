"""Made-up engines, so that the tests need no download."""

import numpy as np
import pandas as pd
import pytest

from engine_health.data import SENSORS, SETTINGS

SIX_CONDITIONS = np.array(
    [[0, 0, 100], [10, 0.25, 100], [20, 0.7, 100], [25, 0.62, 60], [35, 0.84, 100], [42, 0.84, 100]]
)


def make_fleet(
    lives: list[int], conditions: int = 1, seed: int = 0, fan: bool = False
) -> pd.DataFrame:
    """Engines that wear out faster and faster. Sensor 1 never changes within a condition."""
    rng = np.random.default_rng(seed)
    frames = []
    for engine, life in enumerate(lives, start=1):
        cycle = np.arange(1, life + 1)
        condition = rng.integers(conditions, size=life)
        wear = 6 * np.exp(-(life - cycle) / 30)
        frame = pd.DataFrame({"engine": engine, "cycle": cycle})
        frame[SETTINGS] = SIX_CONDITIONS[condition] + rng.normal(0, 0.001, (life, 3))
        for number, name in enumerate(SENSORS, start=1):
            direction = -1 if fan and number % 2 else 1
            frame[name] = 500 + 50 * condition + direction * wear + rng.normal(0, 1, life)
        frame["sensor_1"] = 518.67 + condition
        frame["cycles_left"] = life - cycle
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def fleet() -> pd.DataFrame:
    return make_fleet([150, 180, 200, 220, 160, 170, 190, 210])


@pytest.fixture
def six_condition_fleet() -> pd.DataFrame:
    return make_fleet([200, 220, 240, 260], conditions=6)


@pytest.fixture
def data_folder(tmp_path):
    """A small FD001 in NASA's file format. The second test engine has more than 125 cycles left."""
    columns = ["engine", "cycle", *SETTINGS, *SENSORS]
    make_fleet([150, 180])[columns].to_csv(
        tmp_path / "train_FD001.txt", sep=" ", header=False, index=False
    )
    make_fleet([60, 40, 12], seed=1)[columns].to_csv(
        tmp_path / "test_FD001.txt", sep=" ", header=False, index=False
    )
    (tmp_path / "RUL_FD001.txt").write_text("20 \n140 \n70 \n")
    return tmp_path
