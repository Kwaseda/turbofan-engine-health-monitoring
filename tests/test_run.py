import json

import pytest

import run
from engine_health.data import CONDITIONS
from engine_health.evaluate import MODELS


def fake_validation(best):
    models = {
        name: {"rmse_within_cap": 5 if name == best else 9, "range": [[0, 0]] * 3}
        for name in MODELS
    }
    return {subset: {"predict": models} for subset in CONDITIONS}


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "RESULTS", tmp_path)
    monkeypatch.setattr(run, "TEST_FILE", tmp_path / "test.json")
    monkeypatch.setattr(run, "score_test", lambda folder, subset, ranges, final: final)
    for subset, content in fake_validation("svr").items():
        (tmp_path / f"validate_{subset}.json").write_text(json.dumps(content))
    return tmp_path


def test_the_final_model_has_the_lowest_error():
    assert run.choose_model(fake_validation("linear")) == "linear"


def test_the_test_engines_are_scored_once(results, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run.py", "test"])
    run.main()
    assert json.loads((results / "test.json").read_text()) == dict.fromkeys(CONDITIONS, "svr")
    with pytest.raises(SystemExit, match="scored once"):
        run.main()


def test_the_test_waits_for_the_validation(results, monkeypatch):
    (results / "validate_FD003.json").unlink()
    monkeypatch.setattr("sys.argv", ["run.py", "test"])
    with pytest.raises(SystemExit, match="FD003"):
        run.main()
    assert not (results / "test.json").exists()


def test_a_partial_test_run_is_refused(results, monkeypatch):
    monkeypatch.setattr("sys.argv", ["run.py", "test", "--only", "FD001"])
    with pytest.raises(SystemExit):
        run.main()
    assert not (results / "test.json").exists()
