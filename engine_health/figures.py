"""The three pictures in the README."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from engine_health import detect, diagnose, evaluate
from engine_health.data import CONDITIONS, load_train
from engine_health.prognose import TARGET_CAP

BLUE, ORANGE = "#257de0", "#f47230"
INK, GREY, LIGHT = "#191919", "#666666", "#e4e4e4"
SHOWN = "FD004"  # the hardest subset: six flight conditions and both faults

STYLE = {
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": GREY,
    "axes.labelcolor": GREY,
    "axes.titlesize": 10.5,
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": LIGHT,
    "grid.linewidth": 0.6,
    "xtick.color": GREY,
    "ytick.color": GREY,
    "text.color": INK,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
}


def _pick_engines(new, predicted: np.ndarray, lives: pd.Series) -> tuple[int, int]:
    """By rule, not by looks: the engine with the median life, and the one predicted worst."""
    typical = int(lives.sort_values().index[len(lives) // 2])
    near = new.cycles_left <= TARGET_CAP
    worst = pd.Series((predicted - new.cycles_left)[near] ** 2).groupby(new.engine[near]).mean()
    return typical, int(worst.idxmax())


def draw_engines(folder: Path, validation: dict, final: str, target: Path) -> None:
    """Two engines the models never saw, followed through all three questions."""
    train = load_train(folder, SHOWN)
    fitted, held_out = next(evaluate.folds(train))
    scaler = detect.fit_scaler(fitted, CONDITIONS[SHOWN])
    limit = detect.fit_limit(detect.drift(fitted, scaler), scaler.sensors)
    drifted = detect.drift(held_out, scaler)
    alarms = detect.alarm_rows(drifted, scaler.sensors, limit)
    known, new = evaluate.windows_for(fitted, held_out, SHOWN)
    predicted = evaluate.fit_model(final, known, seed=0)(new)
    low, high = evaluate.apply_range(predicted, validation[SHOWN]["predict"][final]["range"])
    lives = held_out.groupby("engine")["cycle"].max()
    noise = 2 * diagnose.NOISE

    figure, axes = plt.subplots(3, 2, figsize=(10, 7.6), sharex="col", sharey="row")
    names = ("Engine with the median life", "Engine predicted worst")
    for column, (engine, name) in enumerate(
        zip(_pick_engines(new, predicted, lives), names, strict=True)
    ):
        rows = drifted[drifted["engine"] == engine]
        mine = new.engine == engine
        top, middle, bottom = axes[:, column]

        top.plot(rows["cycle"], detect.drift_size(rows, scaler.sensors), color=BLUE, lw=2)
        top.axhline(limit, color=GREY, lw=1.5, ls=(0, (6, 4)))
        top.set_title(f"{name}\nIs something wrong?")

        middle.axhspan(-noise, noise, color=LIGHT)
        middle.plot(rows["cycle"], rows[diagnose.BYPASS_RATIO], color=BLUE, lw=2)
        middle.set_title("Which fault? Bypass ratio: up is compressor, down is fan")

        cycle = new.cycle[mine]
        bottom.fill_between(cycle, low[mine], high[mine], color=BLUE, alpha=0.18, lw=0)
        bottom.plot(cycle, predicted[mine], color=BLUE, lw=2, label="predicted, with 80% range")
        bottom.plot(cycle, new.cycles_left[mine], color=ORANGE, lw=2, label="true")
        bottom.set_title("How long is left?")
        bottom.set_xlabel("Cycles flown")

        if engine in alarms.index:
            alarm = alarms.loc[[engine]]
            at = int(alarm["cycle"].iloc[0])
            for axis in (top, middle, bottom):
                axis.axvline(at, color=INK, lw=1)
            left = int(alarm["cycles_left"].iloc[0])
            call = diagnose.by_bypass_ratio(alarm).iloc[0]
            side = "right" if at > rows["cycle"].max() / 2 else "left"
            for axis, note in ((top, f"alarm, {left} cycles left"), (middle, f"call: {call}")):
                height = axis.get_xaxis_transform()
                axis.text(at, 0.97, f"  {note}  ", va="top", ha=side, transform=height)
    axes[0, 0].text(axes[0, 0].get_xlim()[0], limit, f" limit {limit:.2f}", color=GREY, va="bottom")
    axes[1, 0].text(axes[1, 0].get_xlim()[0], -noise, " too small to call", color=GREY, va="top")
    axes[0, 0].set_ylabel("Drift, all sensors")
    axes[1, 0].set_ylabel("Drift, one sensor")
    axes[2, 0].set_ylabel("Cycles left")
    axes[2, 1].legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def draw_diagnosis(validation: dict, target: Path) -> None:
    """What each rule says about every engine, from early in its life until failure."""
    rules = (("bypass_ratio", "One sensor: the bypass ratio"), ("nearest_group", "Nearest group"))
    kinds = (("agree", BLUE), ("undecided", LIGHT), ("disagree", ORANGE))
    figure, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, sharey=True)
    for column, subset in enumerate(evaluate.ONE_FAULT):
        for row, (rule, label) in enumerate(rules):
            axis = axes[row, column]
            by_lead = validation[subset]["diagnose"]["by_cycles_left"][rule]
            place = np.arange(len(evaluate.LEADS))
            engines = np.array([by_lead[str(lead)]["engines"] for lead in evaluate.LEADS])
            bottom = np.zeros(len(place))
            for kind, color in kinds:
                count = np.array([by_lead[str(lead)][kind] for lead in evaluate.LEADS])
                share = 100 * count / engines
                axis.bar(place, share, 0.7, bottom, color=color, edgecolor="white", label=kind)
                bottom += share
            for x, count in zip(place, engines, strict=True):
                axis.text(x, 102, count, ha="center", color=GREY, fontsize=8)
            axis.set_title(f"{subset}. {label}", pad=14)
            axis.set_xticks(place, evaluate.LEADS)
            axis.grid(axis="x", visible=False)
    for axis in axes[1]:
        axis.set_xlabel("Cycles left before failure")
    for axis in axes[:, 0]:
        axis.set_ylabel("Engines (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.05))
    figure.savefig(target)
    plt.close(figure)


def draw_predictions(test: dict, target: Path) -> None:
    """Every test engine: what was predicted, and what was true."""
    figure, axes = plt.subplots(1, 4, figsize=(12, 3.5), sharex=True, sharey=True)
    for axis, (subset, results) in zip(axes, test.items(), strict=True):
        final = results["final"]
        truth, predicted, low, high = (
            np.array(final[name]) for name in ("truth", "predicted", "low", "high")
        )
        axis.vlines(truth, low, high, color=BLUE, alpha=0.25, lw=1)
        axis.scatter(truth, predicted, color=BLUE, s=16, edgecolor="white", linewidth=0.5, zorder=3)
        axis.plot([0, 200], [0, 200], color=GREY, lw=1.5, ls=(0, (6, 4)))
        axis.set_title(f"{subset}\n{final['inside_range']} of {final['engines']} inside the range")
        axis.set_xlabel("True cycles left")
    axes[0].set_ylabel("Predicted cycles left")
    axes[0].text(
        150,
        158,
        "perfect",
        color=GREY,
        rotation=45,
        ha="center",
        va="center",
        rotation_mode="anchor",
    )
    figure.tight_layout()
    figure.savefig(target)
    plt.close(figure)


def draw_all(folder: Path, validation: dict, final: str, results: Path) -> None:
    with plt.rc_context(STYLE):
        draw_engines(folder, validation, final, results / "one_engine.png")
        draw_diagnosis(validation, results / "diagnosis.png")
        test = results / "test.json"
        if test.exists():
            draw_predictions(
                json.loads(test.read_text(encoding="utf-8")), results / "predictions.png"
            )
