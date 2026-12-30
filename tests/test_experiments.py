"""Provjere eksperimenta E1: svi parovi skup × konfiguracija, paralelno izvođenje, brza provjera i sažetak."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from sdp.config import load_config
from sdp.data import load_processed
from sdp.evaluate import evaluate
from sdp.experiments import run_e1, summarize
from sdp.methods import Configuration, build_model

# Umanjeni plan da testovi traju sekunde: 3 konfiguracije × 2 ponavljanja × 5 preklopa.
SMALL = {**load_config(), "methods": ["none", "smote", "balanced_rf"], "classifiers": ["lr"],
         "cv": {"n_splits": 5, "n_repeats": 2}}
CONFIGS = [Configuration("none", "lr"), Configuration("smote", "lr"), Configuration("balanced_rf")]


@pytest.fixture
def workspace(tmp_path):
    """Mape kakve ostavlja ``python -m sdp data``: tri obrađena skupa, od kojih jedan nije odabran."""
    data_dir, results_dir = tmp_path / "processed", tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    sizes = {"mali": 80, "veliki": 160, "neodabran": 80}
    for seed, (name, n) in enumerate(sizes.items()):
        X, y = make_classification(n_samples=n, n_features=5, weights=[0.8], class_sep=0.7, random_state=seed)
        pd.DataFrame(X, columns=list("abcde")).assign(defective=y).to_csv(data_dir / f"{name}.csv", index=False)
    pd.DataFrame({"dataset": list(sizes), "selected": [True, True, False]}).to_csv(
        results_dir / "datasets.csv", index=False)
    return {"data_dir": data_dir, "results_dir": results_dir}


def read_folds(workspace):
    return pd.read_csv(workspace["results_dir"] / "e1_folds.csv", float_precision="round_trip")


# ---------------------------------------------------------------- puno izvođenje
def test_every_configuration_runs_on_every_selected_dataset(workspace):
    run_e1(SMALL, **workspace)

    rows = read_folds(workspace)[["dataset", "config", "repeat", "fold"]].itertuples(index=False, name=None)
    assert list(rows) == list(product(["mali", "veliki"], ["none+lr", "smote+lr", "balanced_rf"], range(2), range(5)))


def test_parallel_run_gives_the_same_numbers_as_each_configuration_alone(workspace):
    """Rezultat ne smije ovisiti o broju jezgri ni o tome koji je posao prije završio."""
    run_e1(SMALL, n_jobs=2, **workspace)

    alone = pd.concat([evaluate(load_processed(name, workspace["data_dir"]), config, SMALL)
                       for name in ("mali", "veliki") for config in CONFIGS], ignore_index=True)
    pd.testing.assert_frame_equal(read_folds(workspace).drop(columns="fit_seconds"),
                                  alone.drop(columns="fit_seconds"), check_exact=True)


# ---------------------------------------------------------------- brza provjera i nastavak
@pytest.mark.parametrize("quick", [{"datasets": ["mali"]}, {"n_repeats": 1}], ids=["skupovi", "ponavljanja"])
def test_quick_check_does_not_overwrite_the_full_results(quick, workspace):
    files = [workspace["results_dir"] / name for name in ("e1_folds.csv", "e1_summary.csv")]
    for file in files:
        file.write_text("rezultati punog izvođenja")

    run_e1(SMALL, n_jobs=1, **quick, **workspace)
    assert [file.read_text() for file in files] == ["rezultati punog izvođenja"] * 2


def test_full_run_trains_only_what_the_quick_check_did_not(workspace, monkeypatch):
    trained = []

    def counting_build(config, cfg):
        trained.append(config.name)
        return build_model(config, cfg)

    monkeypatch.setattr("sdp.evaluate.build_model", counting_build)      # n_jobs=1: sve se izvodi u ovom procesu

    run_e1(SMALL, datasets=["mali"], n_repeats=1, n_jobs=1, **workspace)
    assert len(trained) == 3 * 5                           # 3 konfiguracije × 5 preklopa na jednom skupu

    run_e1(SMALL, n_jobs=1, **workspace)
    assert len(trained) == 2 * 3 * 10                      # ukupno koliko i jedno puno izvođenje
    assert len(read_folds(workspace)) == 2 * 3 * 10


# ---------------------------------------------------------------- sažetak
def test_summary_is_mean_and_sample_std_over_folds():
    folds = pd.DataFrame({
        "dataset": ["b", "b", "b", "b", "a", "a"], "corpus": "ck",
        "config": ["none+lr", "none+lr", "balanced_rf", "balanced_rf", "none+lr", "none+lr"],
        "method": ["none", "none", "balanced_rf", "balanced_rf", "none", "none"],
        "classifier": ["lr", "lr", "-", "-", "lr", "lr"],
        "repeat": 0, "fold": [0, 1, 0, 1, 0, 1],
        "mcc": [0.2, 0.4, 0.1, 0.1, 0.0, 0.6],
        "fit_seconds": [1.0, 3.0, 2.0, 2.0, 1.0, 1.0],
    })
    summary = summarize(folds)

    assert list(summary.columns) == ["dataset", "corpus", "config", "method", "classifier",
                                     "mcc_mean", "mcc_std", "fit_seconds_mean", "fit_seconds_std"]
    assert summary[["dataset", "config"]].values.tolist() == [["b", "none+lr"], ["b", "balanced_rf"], ["a", "none+lr"]]
    assert summary["mcc_mean"].tolist() == pytest.approx([0.3, 0.1, 0.3])
    assert summary["mcc_std"].tolist() == pytest.approx([np.sqrt(0.02), 0, np.sqrt(0.18)])     # dijeli se s n - 1
    assert summary["fit_seconds_mean"].tolist() == pytest.approx([2, 2, 1])


def test_full_run_writes_the_summary_it_returns(workspace):
    returned = run_e1(SMALL, n_jobs=1, **workspace)

    written = pd.read_csv(workspace["results_dir"] / "e1_summary.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(written, returned, check_exact=True)
    folds = read_folds(workspace)
    smote_on_veliki = folds[(folds["dataset"] == "veliki") & (folds["config"] == "smote+lr")]
    row = written.set_index(["dataset", "config"]).loc[("veliki", "smote+lr")]
    assert len(written) == 2 * 3
    assert row["pr_auc_mean"] == pytest.approx(sum(smote_on_veliki["pr_auc"]) / 10)
