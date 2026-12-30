"""Provjere naredbe ``python -m sdp e1``: opcije i poruke o pogrešnom pozivu."""

import pandas as pd
import pytest

from sdp.__main__ import main


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Bilježi pozive umjesto pokretanja eksperimenta, koji na svim skupovima traje dugo."""
    calls = []

    def fake_run_e1(**options):
        calls.append(options)
        return pd.DataFrame({"dataset": ["JM1", "JM1", "kc2", "kc2"], "config": ["none+lr", "smote+rf"] * 2,
                             "mcc_mean": [0.1, 0.3, 0.3, 0.4], "pr_auc_mean": [0.2, 0.5, 0.4, 0.6]})

    monkeypatch.setattr("sdp.experiments.run_e1", fake_run_e1)
    monkeypatch.setattr("sdp.config.DATA_PROCESSED", tmp_path)          # kao da su podaci pripremljeni
    return calls


def test_quick_check_options_reach_the_experiment(calls):
    assert main(["e1", "--datasets", "JM1, kc2", "--n-repeats", "2", "--n-jobs", "3"]) == 0
    assert calls == [{"datasets": ["JM1", "kc2"], "n_repeats": 2, "n_jobs": 3}]


def test_without_options_the_whole_plan_runs_on_all_cores(calls):
    assert main(["e1"]) == 0
    assert calls == [{"datasets": None, "n_repeats": None, "n_jobs": -1}]


def test_configurations_are_listed_from_best_to_worst_mean_mcc(calls, capsys):
    main(["e1"])
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [line for line in lines if line and line[0] in ("none+lr", "smote+rf")] == [
        ["smote+rf", "0.35", "0.55"], ["none+lr", "0.20", "0.30"]]


@pytest.mark.parametrize("name", ["jm1", "prop-2"], ids=["tipfeler", "skup koji nije odabran"])
def test_dataset_outside_the_plan_is_rejected_before_anything_runs(name, calls, capsys):
    with pytest.raises(SystemExit) as error:
        main(["e1", "--datasets", f"kc2,{name}"])
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "nisu među odabranim skupovima" in message and message.rstrip().endswith(name)
    assert calls == []


def test_unprepared_data_is_reported_before_anything_runs(calls, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sdp.config.DATA_PROCESSED", tmp_path / "nema")
    assert main(["e1"]) == 1
    assert "python -m sdp data" in capsys.readouterr().err
    assert calls == []
