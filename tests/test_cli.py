"""Provjere naredbi ``python -m sdp e1`` i ``e2``: opcije, ispis i poruke o pogrešnom pozivu."""

import pandas as pd
import pytest

from sdp.__main__ import main

SUMMARIES = {
    "e1": pd.DataFrame({"dataset": ["JM1", "JM1", "kc2", "kc2"], "config": ["none+lr", "smote+rf"] * 2,
                        "mcc_mean": [0.1, 0.3, 0.3, 0.4], "pr_auc_mean": [0.2, 0.5, 0.4, 0.6]}),
    "e2": pd.DataFrame({"dataset": ["JM1"] * 4 + ["PC5"] * 4, "ir": [2, 2, 40, 40] * 2, "sample_seed": 0,
                        "config": ["none+rf", "balanced_rf"] * 4,
                        "mcc_mean": [0.4, 0.5, -0.002, 0.2, 0.6, 0.7, 0.0, 0.4],
                        "pr_auc_mean": [0.8, 0.7, 0.1, 0.2, 0.6, 0.5, 0.3, 0.2]}),
}


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Bilježi pozive umjesto pokretanja eksperimenata, koji na svim skupovima traju dugo."""
    calls = []

    def fake_run(name):
        def run(**options):
            calls.append((name, options))
            return SUMMARIES[name]
        return run

    for name in SUMMARIES:
        monkeypatch.setattr(f"sdp.experiments.run_{name}", fake_run(name))
    monkeypatch.setattr("sdp.config.DATA_PROCESSED", tmp_path)          # kao da su podaci pripremljeni
    return calls


def printed_rows(capsys):
    return [line.split() for line in capsys.readouterr().out.splitlines() if line.strip()]


@pytest.mark.parametrize("command, names", [("e1", ["JM1", "kc2"]), ("e2", ["JM1", "PC5"])], ids=["e1", "e2"])
def test_quick_check_options_reach_the_experiment(command, names, calls):
    assert main([command, "--datasets", ", ".join(names), "--n-repeats", "2", "--n-jobs", "3"]) == 0
    assert calls == [(command, {"datasets": names, "n_repeats": 2, "n_jobs": 3})]


@pytest.mark.parametrize("command", ["e1", "e2"])
def test_without_options_the_whole_plan_runs_on_all_cores(command, calls):
    assert main([command]) == 0
    assert calls == [(command, {"datasets": None, "n_repeats": None, "n_jobs": -1})]


def test_e1_lists_configurations_from_best_to_worst_mean_mcc(calls, capsys):
    main(["e1"])
    assert [row for row in printed_rows(capsys) if row[0] in ("none+lr", "smote+rf")] == [
        ["smote+rf", "0.35", "0.55"], ["none+lr", "0.20", "0.30"]]


def test_e2_shows_mean_mcc_and_pr_auc_for_every_method_and_ir(calls, capsys):
    main(["e2"])
    rows = printed_rows(capsys)
    assert [row for row in rows if row[0] == "ir"] == [["ir", "2", "40"]] * 2
    assert [row for row in rows if row[0] in ("none+rf", "balanced_rf")] == [
        ["none+rf", "0.50", "0.00"], ["balanced_rf", "0.60", "0.30"],           # MCC; -0,001 nije "-0.00"
        ["none+rf", "0.70", "0.20"], ["balanced_rf", "0.60", "0.20"]]           # PR-AUC


@pytest.mark.parametrize("command, name", [("e1", "jm1"), ("e1", "prop-2"), ("e2", "kc2")],
                         ids=["tipfeler", "skup koji nije odabran", "skup samo za E1"])
def test_dataset_outside_the_plan_is_rejected_before_anything_runs(command, name, calls, capsys):
    with pytest.raises(SystemExit) as error:
        main([command, "--datasets", f"JM1,{name}"])
    assert error.value.code == 2
    assert capsys.readouterr().err.rstrip().endswith(f"nisu u planu za {command.upper()}: {name}")
    assert calls == []


@pytest.mark.parametrize("command", ["e1", "e2"])
def test_unprepared_data_is_reported_before_anything_runs(command, calls, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("sdp.config.DATA_PROCESSED", tmp_path / "nema")
    assert main([command]) == 1
    assert "python -m sdp data" in capsys.readouterr().err
    assert calls == []
