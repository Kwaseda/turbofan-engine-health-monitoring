"""Run the project.

python run.py validate            detect, diagnose and predict, on held-out training engines
python run.py validate --only FD001
python run.py test                score the predictions on NASA's test engines, once
python run.py figures             draw the pictures in the README
"""

import argparse
import json
import sys
from pathlib import Path

from engine_health.data import CONDITIONS
from engine_health.evaluate import MODELS, score_test, validate

RESULTS = Path("results")
TEST_FILE = RESULTS / "test.json"


def save(path: Path, results: dict) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {path}")


def load_validation() -> dict:
    missing = [name for name in CONDITIONS if not (RESULTS / f"validate_{name}.json").exists()]
    if missing:
        sys.exit(f"Run validate first: no results for {', '.join(missing)}")
    return {
        name: json.loads((RESULTS / f"validate_{name}.json").read_text(encoding="utf-8"))
        for name in CONDITIONS
    }


def choose_model(validation: dict) -> str:
    """The final model has the lowest RMSE on held-out engines, over the four subsets together."""
    total = {
        name: sum(subset["predict"][name]["rmse_within_cap"] for subset in validation.values())
        for name in MODELS
    }
    return min(total, key=total.get)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("step", choices=["validate", "test", "figures"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--only", choices=list(CONDITIONS), help="validate one subset")
    parser.add_argument("--again", action="store_true", help="repeat the test scoring")
    options = parser.parse_args()
    if options.only and options.step != "validate":
        parser.error("--only works with validate")

    if options.step == "validate":
        for subset in [options.only] if options.only else CONDITIONS:
            save(RESULTS / f"validate_{subset}.json", validate(options.data, subset))
    elif options.step == "test":
        if TEST_FILE.exists() and not options.again:
            sys.exit(
                f"{TEST_FILE} exists. The test engines are scored once. Use --again to repeat."
            )
        validation = load_validation()
        final = choose_model(validation)
        results = {
            subset: score_test(
                options.data, subset, validation[subset]["predict"][final]["range"], final
            )
            for subset in CONDITIONS
        }
        save(TEST_FILE, results)
    else:
        from engine_health.figures import draw_all

        validation = load_validation()
        draw_all(options.data, validation, choose_model(validation), RESULTS)


if __name__ == "__main__":
    main()
