"""Provjere eksperimenata E1 i E2: poduzorci, puno izvođenje, brza provjera, nastavak i sažetak."""

from itertools import pairwise, product

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from sdp.config import load_config
from sdp.data import Dataset, load_processed
from sdp.evaluate import evaluate
from sdp.experiments import run_e1, run_e2, subsample, summarize
from sdp.methods import Configuration, build_model

CFG = load_config()
# Umanjeni plan da testovi traju sekunde: 3 konfiguracije × 2 ponavljanja × 5 preklopa.
SMALL = {**CFG, "methods": ["none", "smote", "balanced_rf"], "classifiers": ["lr"],
         "cv": {"n_splits": 5, "n_repeats": 2}}
CONFIGS = [Configuration("none", "lr"), Configuration("smote", "lr"), Configuration("balanced_rf")]
# E2 s istim konfiguracijama na 2 skupa × 2 razine IR-a × 2 seeda = 8 poduzoraka. Klasifikator i CV za E1
# namjerno su drugi, da se vidi uzima li E2 svoje.
SMALL_E2 = {**SMALL, "classifiers": ["gb"], "cv": {"n_splits": 4, "n_repeats": 3},
            "models": {**CFG["models"], "balanced_rf": {"n_estimators": 10}},
            "e2": {"datasets": ["veliki", "neodabran"], "n_clean": 40, "ir_levels": [2, 4], "n_seeds": 2,
                   "classifier": "lr", "cv": {"n_splits": 5, "n_repeats": 2}}}


@pytest.fixture
def workspace(tmp_path):
    """Mape kakve ostavlja ``python -m sdp data``: tri obrađena skupa, od kojih jedan nije odabran."""
    data_dir, results_dir = tmp_path / "processed", tmp_path / "results"
    data_dir.mkdir()
    results_dir.mkdir()
    sizes = {"mali": 80, "veliki": 160, "neodabran": 160}
    for seed, (name, n) in enumerate(sizes.items()):
        X, y = make_classification(n_samples=n, n_features=5, weights=[0.8], class_sep=0.7, random_state=seed)
        pd.DataFrame(X, columns=list("abcde")).assign(defective=y).to_csv(data_dir / f"{name}.csv", index=False)
    pd.DataFrame({"dataset": list(sizes), "selected": [True, True, False]}).to_csv(
        results_dir / "datasets.csv", index=False)
    return {"data_dir": data_dir, "results_dir": results_dir}


def read_folds(workspace, experiment="e1"):
    return pd.read_csv(workspace["results_dir"] / f"{experiment}_folds.csv", float_precision="round_trip")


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
@pytest.mark.parametrize("quick", [{"datasets": ["veliki"]}, {"n_repeats": 1}], ids=["skupovi", "ponavljanja"])
@pytest.mark.parametrize("run, cfg", [(run_e1, SMALL), (run_e2, SMALL_E2)], ids=["e1", "e2"])
def test_quick_check_does_not_overwrite_the_full_results(run, cfg, quick, workspace):
    files = [workspace["results_dir"] / f"{name}.csv" for name in ("e1_folds", "e1_summary", "e2_folds", "e2_summary")]
    for file in files:
        file.write_text("rezultati punog izvođenja")

    run(cfg, n_jobs=1, **quick, **workspace)
    assert [file.read_text() for file in files] == ["rezultati punog izvođenja"] * 4


@pytest.mark.parametrize("run, cfg", [(run_e1, SMALL), (run_e2, SMALL_E2)], ids=["e1", "e2"])
def test_zero_repeats_is_an_error_and_not_a_full_run(run, cfg, workspace):
    with pytest.raises(ValueError):
        run(cfg, n_repeats=0, n_jobs=1, **workspace)


@pytest.mark.parametrize("run, cfg, name, n_quick, n_full", [
    (run_e1, SMALL, "e1", 1, 2),                           # broj skupova u brzoj provjeri i u punom izvođenju
    (run_e2, SMALL_E2, "e2", 4, 8),                        # broj poduzoraka
], ids=["e1", "e2"])
def test_full_run_trains_only_what_the_quick_check_did_not(run, cfg, name, n_quick, n_full, workspace, monkeypatch):
    trained = []

    def counting_build(config, cfg):
        trained.append(config.name)
        return build_model(config, cfg)

    monkeypatch.setattr("sdp.evaluate.build_model", counting_build)      # n_jobs=1: sve se izvodi u ovom procesu

    run(cfg, datasets=["veliki"], n_repeats=1, n_jobs=1, **workspace)
    assert len(trained) == n_quick * 3 * 5                 # 3 konfiguracije × 5 preklopa

    run(cfg, n_jobs=1, **workspace)
    assert len(trained) == n_full * 3 * 10                 # ukupno koliko i jedno puno izvođenje
    assert len(read_folds(workspace, name)) == n_full * 3 * 10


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


# ---------------------------------------------------------------- E2: poduzorci s kontroliranim IR-om
@pytest.fixture
def pool():
    """2000 ispravnih i 500 neispravnih modula; po stupcu ``id`` vidi se koji su odabrani."""
    y = np.random.default_rng(0).permutation([0] * 2000 + [1] * 500)
    return Dataset("skup", "test", pd.DataFrame({"id": np.arange(2500)}), y)


def chosen(sample, label):
    return set(sample.X["id"][sample.y == label])


@pytest.mark.parametrize("ir, n_defective", [(2, 400), (5, 160), (10, 80), (20, 40), (40, 20)])
def test_subsample_has_the_class_counts_from_the_plan(ir, n_defective, pool):
    sample = subsample(pool, ir, 0, CFG)

    assert np.bincount(sample.y).tolist() == [800, n_defective]
    assert sample.X["id"].is_unique                        # poduzorkovanje, a ne ponavljanje modula
    assert sample.y.tolist() == pool.y[sample.X["id"]].tolist()      # oznaka ostaje uz svoj modul


def test_only_the_number_of_defects_changes_between_ir_levels(pool):
    """Inače bi razlika između dva IR-a dijelom bila posljedica drukčijeg izbora modula."""
    samples = [subsample(pool, ir, 0, CFG) for ir in (2, 5, 10, 20, 40)]
    assert all(chosen(sample, 0) == chosen(samples[0], 0) for sample in samples)
    assert all(chosen(more, 1) > chosen(fewer, 1) for more, fewer in pairwise(samples))


@pytest.mark.parametrize("label", [0, 1], ids=["ispravni", "neispravni"])
def test_every_seed_draws_its_own_modules(label, pool):
    draws = [chosen(subsample(pool, 10, seed, CFG), label) for seed in range(5)]
    assert all(a != b for i, a in enumerate(draws) for b in draws[:i])

    assert chosen(subsample(pool, 10, 0, CFG), label) == draws[0]
    assert chosen(subsample(pool, 10, 0, {**CFG, "seed": 7}), label) != draws[0]   # glavni seed vrijedi i ovdje


@pytest.mark.parametrize("n_clean, n_defective", [(799, 500), (2000, 399)], ids=["ispravnih", "neispravnih"])
def test_too_few_modules_is_an_error_and_not_a_smaller_sample(n_clean, n_defective):
    y = np.array([0] * n_clean + [1] * n_defective)
    with pytest.raises(ValueError, match="skup"):
        subsample(Dataset("skup", "test", pd.DataFrame({"id": np.arange(len(y))}), y), 2, 0, CFG)


# ---------------------------------------------------------------- E2: izvođenje
def test_e2_runs_every_method_on_every_subsample(workspace):
    run_e2(SMALL_E2, **workspace)

    rows = read_folds(workspace, "e2")[["dataset", "ir", "sample_seed", "config", "repeat", "fold"]]
    assert list(rows.itertuples(index=False, name=None)) == list(product(
        ["veliki", "neodabran"], [2, 4], range(2), ["none+lr", "smote+lr", "balanced_rf"], range(2), range(5)))


def test_e2_results_stay_with_their_subsample(workspace):
    """Poduzorci istog skupa imaju isto ime, pa se njihovi rezultati ne smiju zamijeniti ni prepisati."""
    run_e2(SMALL_E2, n_jobs=2, **workspace)

    cfg = {**SMALL_E2, "cv": SMALL_E2["e2"]["cv"]}
    for (name, ir, seed), rows in read_folds(workspace, "e2").groupby(["dataset", "ir", "sample_seed"]):
        sample = subsample(load_processed(name, workspace["data_dir"]), ir, seed, cfg)
        alone = pd.concat([evaluate(sample, config, cfg) for config in CONFIGS], ignore_index=True)
        pd.testing.assert_frame_equal(rows.reset_index(drop=True).drop(columns="fit_seconds"),
                                      alone.drop(columns="fit_seconds"), check_exact=True)


def test_e2_summary_keeps_subsamples_apart(workspace):
    """Hipoteza H2 uspoređuje metode po paru (skup, seed), pa se seedovi ovdje još ne smiju uprosječiti."""
    returned = run_e2(SMALL_E2, n_jobs=1, **workspace)

    written = pd.read_csv(workspace["results_dir"] / "e2_summary.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(written, returned, check_exact=True)
    assert list(written.columns[:7]) == ["dataset", "corpus", "ir", "sample_seed", "config", "method", "classifier"]
    assert len(written) == 8 * 3

    folds = read_folds(workspace, "e2").set_index(["dataset", "ir", "sample_seed", "config"]).sort_index()
    row = written.set_index(["dataset", "ir", "sample_seed", "config"]).loc[("neodabran", 4, 1, "smote+lr")]
    assert row["mcc_mean"] == pytest.approx(folds.loc[("neodabran", 4, 1, "smote+lr"), "mcc"].sum() / 10)
