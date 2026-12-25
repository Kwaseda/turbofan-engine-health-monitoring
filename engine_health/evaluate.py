"""Score the three parts. Everything except score_test uses training engines only."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from engine_health import detect, diagnose, prognose
from engine_health.data import (
    CONDITIONS,
    ConditionScaler,
    Windows,
    load_test,
    load_train,
    make_windows,
)
from engine_health.metrics import all_metrics, rmse

FOLDS = 5
CUTS = 20  # random points in its life at which each held-out engine is judged
LEADS = [150, 125, 100, 75, 50, 25, 0]  # cycles left at which the diagnosis is checked
ONE_FAULT = {"FD003": "FD001", "FD004": "FD002"}  # same conditions, compressor faults only
RANGE_EDGES = [0, 50, 100, np.inf]  # predictions in the same band share one error range
VALIDATION_SEEDS, TEST_SEEDS = range(3), range(5)

SIMPLE_MODELS = {
    "mean": prognose.fit_mean,
    "age": prognose.fit_age,
    "linear": prognose.fit_linear,
    "svr": prognose.fit_svr,
}
LSTMS = {
    "lstm": prognose.LstmSettings(),
    "lstm_late_x2": prognose.LstmSettings(late_weight=2.0),
}
MODELS = [*SIMPLE_MODELS, *LSTMS]


def fit_model(name: str, train: Windows, seed: int) -> prognose.Predictor:
    """Only the LSTMs depend on the seed."""
    if name in LSTMS:
        return prognose.fit_lstm(train, LSTMS[name], seed)
    return SIMPLE_MODELS[name](train)


def folds(frame: pd.DataFrame) -> Iterator[tuple[pd.DataFrame, pd.DataFrame]]:
    """Five splits by engine. Every engine is held out once."""
    engines = np.random.default_rng(0).permutation(frame["engine"].unique())
    for number in range(FOLDS):
        held_out = frame["engine"].isin(engines[number::FOLDS])
        yield frame[~held_out], frame[held_out]


def windows_for(train: pd.DataFrame, others: pd.DataFrame, subset: str) -> tuple[Windows, Windows]:
    scaler = ConditionScaler(CONDITIONS[subset]).fit(train)
    return tuple(
        make_windows(scaler.transform(frame), scaler.sensors, prognose.WINDOW)
        for frame in (train, others)
    )


# Is something wrong?


def score_detection(train: pd.DataFrame, subset: str) -> dict:
    """Set the limit on four fifths of the engines, count alarms on the rest, five times."""
    results = {}
    lives = train.groupby("engine")["cycle"].max()
    for early in (100, 125, 150):
        by_drift, by_age, limits = [], [], []
        for fitted, held_out in folds(train):
            scaler = detect.fit_scaler(fitted, CONDITIONS[subset])
            limit = detect.fit_limit(detect.drift(fitted, scaler), scaler.sensors, early)
            alarms = detect.alarm_rows(detect.drift(held_out, scaler), scaler.sensors, limit)
            by_drift.append(alarms["cycles_left"].reindex(held_out["engine"].unique()))
            life = lives[held_out["engine"].unique()]
            age = detect.fit_age(lives[fitted["engine"].unique()], early)
            by_age.append((life - age).where(life >= age))
            limits.append(round(limit, 2))
        results[str(early)] = {
            "drift": detect.AlarmReport(pd.concat(by_drift)).summary(early),
            "same_age": detect.AlarmReport(pd.concat(by_age)).summary(early),
            "limits": limits,
        }
    return results


# Which fault is it?


def score_diagnosis(train: pd.DataFrame, one_fault: pd.DataFrame, subset: str) -> dict:
    """Compare the calls with the end-of-life groups, at the alarm and at set points before failure.

    The unit of drift, the alarm limit and the group centres come from other engines than the ones
    that are called. The one-fault subset is never clustered: its engines are only called. That is
    a check on consistency, not on the names: "always compressor" would be right for all of them.
    """
    all_scaler = detect.fit_scaler(train, CONDITIONS[subset])
    drifted = detect.drift(train, all_scaler)
    groups = diagnose.end_of_life_groups(drifted, all_scaler.sensors)
    calls = {"bypass_ratio": [], "nearest_group": []}
    points = {rule: {lead: [] for lead in LEADS} for rule in calls}
    for fitted, held_out in folds(train):
        scaler = detect.fit_scaler(fitted, CONDITIONS[subset])
        known, new = detect.drift(fitted, scaler), detect.drift(held_out, scaler)
        limit = detect.fit_limit(known, scaler.sensors)
        nearest = diagnose.NearestGroup().fit(
            known, scaler.sensors, diagnose.end_of_life_groups(known, scaler.sensors)
        )
        rules = {"bypass_ratio": diagnose.by_bypass_ratio, "nearest_group": nearest.predict}
        for name, rule in rules.items():
            calls[name].append(rule(detect.alarm_rows(new, scaler.sensors, limit)))
            for lead in LEADS:
                rows = new[new["cycles_left"] == lead].set_index("engine")
                points[name][lead].append(rule(rows))

    limit = detect.fit_limit(drifted, all_scaler.sensors)
    others = detect.alarm_rows(detect.drift(one_fault, all_scaler), all_scaler.sensors, limit)
    lives = train.groupby("engine")["cycle"].max()
    return {
        "group_sizes": groups.value_counts().to_dict(),
        "median_life": lives.groupby(groups).median().to_dict(),
        "at_alarm": {
            name: diagnose.agreement(pd.concat(parts), groups) for name, parts in calls.items()
        },
        "by_cycles_left": {
            name: {
                str(lead): diagnose.agreement(pd.concat(parts), groups)
                for lead, parts in leads.items()
            }
            for name, leads in points.items()
        },
        "one_fault_subset": {
            "engines": one_fault["engine"].nunique(),
            **diagnose.by_bypass_ratio(others).value_counts().to_dict(),
        },
    }


# How long is left?


def random_cuts(windows: Windows) -> Windows:
    """Judge each engine at random points over its whole life, as many for every engine."""
    rng = np.random.default_rng(0)
    rows = []
    for engine in np.unique(windows.engine):
        own = np.flatnonzero(windows.engine == engine)
        rows.append(rng.choice(own, min(CUTS, len(own)), replace=False))
    return windows.pick(np.concatenate(rows))


def cut_metrics(truth: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Errors on random cuts. Beyond the cap a model cannot be right, so that part is kept apart.

    The NASA score is a sum, so here it is divided by the number of cuts.
    """
    within = truth <= prognose.TARGET_CAP
    near = all_metrics(truth[within], predicted[within])
    return {
        "rmse_whole_life": rmse(truth, predicted),
        "rmse_within_cap": near["rmse"],
        "mae_within_cap": near["mae"],
        "nasa_per_cut_within_cap": near["nasa_score"] / int(within.sum()),
    }


def score_prediction(train: pd.DataFrame, subset: str, models: list[str] = MODELS) -> dict:
    """Errors on held-out engines, plus the 80% error range of every model."""
    truth, predicted = [], {}
    for fitted, held_out in folds(train):
        known, new = windows_for(fitted, held_out, subset)
        new = random_cuts(new)
        truth.append(new.cycles_left)
        for name in models:
            for seed in VALIDATION_SEEDS if name in LSTMS else [0]:
                guess = fit_model(name, known, seed)(new)
                predicted.setdefault(name, {}).setdefault(seed, []).append(guess)
    truth = np.concatenate(truth)
    results = {}
    for name, by_seed in predicted.items():
        guesses = [np.concatenate(parts) for parts in by_seed.values()]
        metrics = pd.DataFrame([cut_metrics(truth, guess) for guess in guesses])
        everything = np.tile(truth, len(guesses)), np.concatenate(guesses)
        results[name] = {
            **metrics.mean().to_dict(),
            "seeds": metrics["rmse_within_cap"].tolist(),
            "range": error_range(*everything),
        }
    return results


def error_range(truth: np.ndarray, predicted: np.ndarray) -> list[list[float]]:
    """How far the truth lies below and above the prediction in 80% of cases, per band."""
    error = truth - predicted
    band = np.digitize(predicted, RANGE_EDGES[1:-1])
    ranges = []
    for number in range(len(RANGE_EDGES) - 1):
        chosen = error[band == number] if (band == number).any() else error
        ranges.append(np.quantile(chosen, [0.1, 0.9]).tolist())
    return ranges


def apply_range(predicted: np.ndarray, ranges: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    below, above = np.array(ranges)[np.digitize(predicted, RANGE_EDGES[1:-1])].T
    return np.maximum(predicted + below, 0), predicted + above


def score_leaky_split(train: pd.DataFrame, subset: str) -> dict[str, float]:
    """The mistake from the first version: split windows at random instead of engines."""
    windows, _ = windows_for(train, train, subset)
    held_out = np.random.default_rng(0).random(len(windows.engine)) < 1 / FOLDS
    new = random_cuts(windows.pick(held_out))
    return cut_metrics(new.cycles_left, prognose.fit_svr(windows.pick(~held_out))(new))


def called_fault(frame: pd.DataFrame, scaler: ConditionScaler, windows: Windows) -> np.ndarray:
    """The bypass ratio call at the last cycle of each window. Too little history is undecided."""
    calls = diagnose.by_bypass_ratio(detect.drift(frame, scaler).set_index(["engine", "cycle"]))
    keys = pd.MultiIndex.from_arrays([windows.engine, windows.cycle])
    return calls.reindex(keys, fill_value=diagnose.UNDECIDED).to_numpy()


def tell(windows: Windows, fault: np.ndarray) -> Windows:
    """Give the model two extra inputs: compressor or not, fan or not. Undecided is neither."""
    flags = np.column_stack([fault == diagnose.COMPRESSOR, fault == diagnose.FAN])
    return replace(windows, fault=flags.astype(float))


def score_knowing_the_fault(train: pd.DataFrame, subset: str) -> dict:
    """Does the prediction improve when the SVR is told the fault?

    "called" uses the call at that cycle. "best case" uses the end-of-life group, which nobody
    could know in advance.
    """
    scaler = detect.fit_scaler(train, CONDITIONS[subset])
    groups = diagnose.end_of_life_groups(detect.drift(train, scaler), scaler.sensors)
    tables = []
    for fitted, held_out in folds(train):
        unit = detect.fit_scaler(fitted, CONDITIONS[subset])
        known, new = windows_for(fitted, held_out, subset)
        new = random_cuts(new)
        new = new.pick(new.cycles_left <= prognose.TARGET_CAP)
        pairs = {
            "not told": (known, new),
            "called": (
                tell(known, called_fault(fitted, unit, known)),
                tell(new, called_fault(held_out, unit, new)),
            ),
            "best case": (
                tell(known, groups.loc[known.engine].to_numpy()),
                tell(new, groups.loc[new.engine].to_numpy()),
            ),
        }
        table = {name: prognose.fit_svr(fit_on)(ask) for name, (fit_on, ask) in pairs.items()}
        tables.append(pd.DataFrame({"engine": new.engine, "truth": new.cycles_left, **table}))
    table = pd.concat(tables, ignore_index=True)
    return {
        "rmse_within_cap": {name: rmse(table["truth"], table[name]) for name in pairs},
        "change_when_called": paired_change(table, "not told", "called"),
        "change_best_case": paired_change(table, "not told", "best case"),
    }


def paired_change(table: pd.DataFrame, before: str, after: str, draws: int = 2000) -> dict:
    """Change in RMSE with a 95% range from drawing engines again. Below zero means better."""
    squared = table[[before, after]].sub(table["truth"], axis=0) ** 2
    sums = squared.groupby(table["engine"]).sum().to_numpy()
    counts = table.groupby("engine").size().to_numpy()
    chosen = np.random.default_rng(0).integers(len(counts), size=(draws, len(counts)))
    errors = np.sqrt(sums[chosen].sum(axis=1) / counts[chosen].sum(axis=1)[:, None])
    low, high = np.quantile(errors[:, 1] - errors[:, 0], [0.025, 0.975])
    whole = np.sqrt(sums.sum(axis=0) / counts.sum())
    return {"change": float(whole[1] - whole[0]), "low": float(low), "high": float(high)}


def validate(folder: Path, subset: str) -> dict:
    train = load_train(folder, subset)
    results = {
        "detect": score_detection(train, subset),
        "predict": score_prediction(train, subset),
        "leaky_split": score_leaky_split(train, subset),
    }
    if subset in ONE_FAULT:
        one_fault = load_train(folder, ONE_FAULT[subset])
        results["diagnose"] = score_diagnosis(train, one_fault, subset)
        results["knowing_the_fault"] = score_knowing_the_fault(train, subset)
    return results


# The test files


def score_test(
    folder: Path,
    subset: str,
    ranges: list[list[float]],
    final: str,
    models: list[str] = MODELS,
) -> dict:
    """One prediction per test engine, at its last cycle, against the uncapped truth."""
    train, test = load_train(folder, subset), load_test(folder, subset)
    known, all_windows = windows_for(train, test, subset)
    last = all_windows.last_per_engine()
    truth = last.cycles_left
    capped_truth = np.minimum(truth, prognose.TARGET_CAP)
    results = {}
    for name in models:
        predictors = [
            fit_model(name, known, seed) for seed in (TEST_SEEDS if name in LSTMS else [0])
        ]
        if name == final:
            final_model = predictors[0]
        guesses = [predictor(last) for predictor in predictors]
        scores = pd.DataFrame([all_metrics(truth, guess) for guess in guesses])
        results[name] = {
            "rmse": float(scores["rmse"].mean()),
            "mae": float(scores["mae"].mean()),
            "nasa_score_sum": float(scores["nasa_score"].mean()),
            "rmse_capped_truth": float(np.mean([rmse(capped_truth, g) for g in guesses])),
            "rmse_by_seed": scores["rmse"].tolist(),
            "nasa_score_sum_by_seed": scores["nasa_score"].tolist(),
        }
    guess = final_model(last)
    low, high = apply_range(guess, ranges)
    beyond = truth > prognose.TARGET_CAP
    every_window = np.minimum(final_model(all_windows), prognose.TARGET_CAP)
    every_truth = np.minimum(all_windows.cycles_left, prognose.TARGET_CAP)
    return {
        "models": results,
        "final": {
            "name": final,
            "engines": len(truth),
            "inside_range": int(((truth >= low) & (truth <= high)).sum()),
            "engines_beyond_cap": int(beyond.sum()),
            "rmse_beyond_cap": rmse(truth[beyond], guess[beyond]) if beyond.any() else None,
            "rmse_within_cap": rmse(truth[~beyond], guess[~beyond]),
            "rmse_first_version_way": rmse(every_truth, every_window),
            "truth": truth.tolist(),
            "predicted": np.round(guess, 1).tolist(),
            "low": np.round(low, 1).tolist(),
            "high": np.round(high, 1).tolist(),
        },
    }
