import pandas as pd
import pytest
from conftest import make_fleet

from engine_health.detect import drift, fit_scaler
from engine_health.diagnose import (
    COMPRESSOR,
    FAN,
    NOISE,
    UNDECIDED,
    NearestGroup,
    agreement,
    by_bypass_ratio,
    end_of_life_groups,
)


@pytest.fixture
def mixed():
    """Four compressor engines and three fan engines. In the fan engines odd sensors move down."""
    fan = make_fleet([210, 190, 230], seed=5, fan=True)
    fan["engine"] += 4
    fleet = pd.concat([make_fleet([150, 180, 200, 220]), fan], ignore_index=True)
    scaler = fit_scaler(fleet, conditions=1)
    return drift(fleet, scaler), scaler


def test_the_two_groups_are_found_and_named(mixed):
    drifted, scaler = mixed
    groups = end_of_life_groups(drifted, scaler.sensors)
    assert groups.tolist() == [COMPRESSOR] * 4 + [FAN] * 3


def test_a_small_move_is_undecided():
    rows = pd.DataFrame({"sensor_15": [2.2 * NOISE, -2.2 * NOISE, 1.8 * NOISE, -1.8 * NOISE]})
    assert by_bypass_ratio(rows).tolist() == [COMPRESSOR, FAN, UNDECIDED, UNDECIDED]


def test_the_rule_carries_over_to_a_fleet_with_one_fault(mixed):
    _, scaler = mixed
    others = drift(make_fleet([160, 170, 240], seed=9), scaler)
    at_failure = others[others["cycles_left"] == 0].set_index("engine")
    assert by_bypass_ratio(at_failure).tolist() == [COMPRESSOR] * 3


def test_nearest_group_agrees_at_failure(mixed):
    drifted, scaler = mixed
    groups = end_of_life_groups(drifted, scaler.sensors)
    at_failure = drifted[drifted["cycles_left"] == 0].set_index("engine")
    rule = NearestGroup().fit(drifted, scaler.sensors, groups)
    assert rule.predict(at_failure).equals(groups)


def test_undecided_is_counted_apart_from_wrong():
    groups = pd.Series([COMPRESSOR, COMPRESSOR, FAN, FAN], index=[1, 2, 3, 4])
    answers = pd.Series([COMPRESSOR, UNDECIDED, COMPRESSOR, FAN], index=[1, 2, 3, 4])
    counts = agreement(answers, groups)
    assert (counts["agree"], counts["undecided"], counts["disagree"]) == (2, 1, 1)
    assert (counts["compressor_agree"], counts["fan_agree"]) == (1, 1)
