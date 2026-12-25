"""Provjere vrednovanja: metrike, podjele, ponovljivost i nastavak prekinutog izvođenja."""

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from threadpoolctl import threadpool_limits

from sdp.config import load_config
from sdp.data import Dataset
from sdp.evaluate import compute_metrics, evaluate
from sdp.methods import Configuration, build_model

CFG = load_config()
NONE_LR = Configuration("none", "lr")


def with_repeats(n, cfg=CFG):
    return {**cfg, "cv": {**cfg["cv"], "n_repeats": n}}


def assert_same_results(a, b):
    """Sve osim trajanja mora biti jednako do zadnje decimale."""
    pd.testing.assert_frame_equal(a.drop(columns="fit_seconds"), b.drop(columns="fit_seconds"), check_exact=True)


@pytest.fixture(scope="module")
def dataset():
    X, y = make_classification(n_samples=120, n_features=5, weights=[0.8], class_sep=0.7, random_state=0)
    return Dataset("umjetni", "test", pd.DataFrame(X, columns=list("abcde")), y)


@pytest.fixture
def fits(monkeypatch):
    """Broji treniranja; ``fits.stop_at = n`` prekida izvođenje na n-tom, kao Ctrl+C."""
    class Fits(list):
        stop_at = None

    fits = Fits()

    def counting_build(config, cfg):
        if len(fits) + 1 == fits.stop_at:
            raise KeyboardInterrupt
        fits.append(config.name)
        return build_model(config, cfg)

    monkeypatch.setattr("sdp.evaluate.build_model", counting_build)
    return fits


# ---------------------------------------------------------------- metrike
def test_metrics_match_values_calculated_by_hand():
    # moduli poredani od najveće do najmanje ocjene; prva tri su proglašena neispravnima
    y_true = np.array([1, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    y_pred = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    score = np.linspace(0.9, 0.0, 10)

    # TP = 2, FP = 1, FN = 2, TN = 5
    assert compute_metrics(y_true, y_pred, score) == pytest.approx({
        "mcc": (2 * 5 - 1 * 2) / np.sqrt(3 * 4 * 6 * 7),
        "pr_auc": (1 / 1 + 2 / 3 + 3 / 4 + 4 / 8) / 4,      # preciznost na mjestu svakog neispravnog
        "roc_auc": (6 + 5 + 5 + 2) / 24,                    # koliko je ispravnih ispod svakog neispravnog
        "recall": 2 / 4,
        "precision": 2 / 3,
        "f1": 4 / 7,
    })


@pytest.mark.filterwarnings("error")
def test_model_that_never_predicts_a_defect_gets_zero_not_nan():
    y_true = np.array([0] * 8 + [1] * 2)
    metrics = compute_metrics(y_true, np.zeros(10, dtype=int), np.full(10, 0.1))

    assert metrics == {"mcc": 0, "precision": 0, "recall": 0, "f1": 0,
                       "roc_auc": 0.5, "pr_auc": 0.2}       # pogađanje: PR-AUC je udio neispravnih


# ---------------------------------------------------------------- dugi format
def test_one_row_per_fold_in_long_format(dataset):
    result = evaluate(dataset, NONE_LR, CFG)

    assert list(result.columns) == ["dataset", "corpus", "config", "method", "classifier", "repeat", "fold",
                                    "mcc", "pr_auc", "roc_auc", "recall", "precision", "f1", "fit_seconds"]
    assert list(zip(result["repeat"], result["fold"])) == list(product(range(10), range(5)))
    labels = result[["dataset", "corpus", "config", "method", "classifier"]].drop_duplicates()
    assert labels.values.tolist() == [["umjetni", "test", "none+lr", "none", "lr"]]
    assert result.notna().all(axis=None)
    assert (result["fit_seconds"] > 0).all()


def test_scores_belong_to_the_defective_class(dataset):
    """Vjerojatnost krive klase dala bi ROC-AUC ispod 0,5, a PR-AUC bi i dalje izgledao uvjerljivo."""
    assert evaluate(dataset, NONE_LR, CFG)["roc_auc"].mean() > 0.7


def test_ensemble_keeps_its_classifier_label_after_csv(dataset, tmp_path):
    """Prazna oznaka bi se iz CSV-a vratila kao NaN, a groupby takve retke tiho izbaci."""
    evaluate(dataset, Configuration("balanced_rf"), with_repeats(1)).to_csv(tmp_path / "r.csv", index=False)
    assert pd.read_csv(tmp_path / "r.csv").groupby("classifier").size().to_dict() == {"-": 5}


# ---------------------------------------------------------------- pravila 1 i 2: podjele
def test_test_fold_never_reaches_training(dataset, monkeypatch):
    log = []

    class Recorder(DummyClassifier):
        """Pravi klasifikator koji usput bilježi koje je retke dobio."""

        def fit(self, X, y):
            log.append({"fit": set(X.index), "predict": set()})
            assert len(X) == len(y) == len(set(X.index))
            return super().fit(X, y)

        def predict(self, X):
            log[-1]["predict"] |= set(X.index)
            return super().predict(X)

        def predict_proba(self, X):
            log[-1]["predict"] |= set(X.index)
            return super().predict_proba(X)

    monkeypatch.setattr("sdp.evaluate.build_model", lambda config, cfg: Recorder())
    evaluate(dataset, NONE_LR, CFG)

    everything = set(range(120))
    assert len(log) == 50
    for fold in log:
        assert fold["predict"] and fold["fit"] == everything - fold["predict"]
    for repeat in range(10):                               # u svakom ponavljanju svaki je modul jednom u testu
        assert sum(len(f["predict"]) for f in log[5 * repeat:5 * repeat + 5]) == 120
        assert set.union(*(f["predict"] for f in log[5 * repeat:5 * repeat + 5])) == everything
    assert len({frozenset(f["predict"]) for f in log}) == 50   # ponavljanja imaju različite podjele


def test_every_test_fold_has_the_same_share_of_defects(dataset, monkeypatch):
    shares = []

    def spy(y_true, y_pred, score):
        shares.append(y_true.mean())
        return compute_metrics(y_true, y_pred, score)

    monkeypatch.setattr("sdp.evaluate.compute_metrics", spy)
    evaluate(dataset, NONE_LR, with_repeats(2))
    assert max(shares) - min(shares) <= 1 / 24 + 1e-9      # stratificirano: razlika najviše jedan modul od 24


def test_configurations_are_compared_on_the_same_folds(dataset):
    """``threshold`` i ``none`` imaju iste vjerojatnosti, pa se PR-AUC po preklopu poklapa samo ako su i podjele iste."""
    plain, tuned = (evaluate(dataset, Configuration(m, "rf"), with_repeats(1)) for m in ("none", "threshold"))
    assert plain["pr_auc"].nunique() == 5
    assert plain["pr_auc"].tolist() == tuned["pr_auc"].tolist()


# ---------------------------------------------------------------- pravilo 6: ponovljivost
def test_same_seed_gives_same_numbers_and_another_seed_does_not(dataset):
    config, cfg = Configuration("smote", "rf"), with_repeats(1)
    first = evaluate(dataset, config, cfg)
    assert_same_results(first, evaluate(dataset, config, cfg))
    assert first["pr_auc"].tolist() != evaluate(dataset, config, {**cfg, "seed": 7})["pr_auc"].tolist()


def test_result_does_not_depend_on_number_of_threads():
    """Cjelobrojne metrike daju mnogo jednako udaljenih susjeda. Njihov redoslijed ovisi o broju niti, pa bi
    SMOTE uz isti seed na svakom računalu mogao odabrati druge."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(np.zeros((1500, 16)))                  # scikit-learn dijeli pretragu na niti tek iznad 15 stupaca
    X[[0, 1]] = rng.integers(0, 40, (1500, 2))
    dataset = Dataset("cjelobrojni", "test", X, (rng.random(1500) < 0.4).astype(int))

    results = []
    for threads in (1, 4):
        with threadpool_limits(threads):
            results.append(evaluate(dataset, Configuration("smote", "lr"), with_repeats(1)))
    assert_same_results(*results)


# ---------------------------------------------------------------- nastavak prekinutog izvođenja
def test_interrupted_run_continues_where_it_stopped(dataset, tmp_path, fits):
    uninterrupted = evaluate(dataset, NONE_LR, CFG)

    fits.clear()
    fits.stop_at = 8
    with pytest.raises(KeyboardInterrupt):
        evaluate(dataset, NONE_LR, CFG, tmp_path)
    assert len(fits) == 7

    fits.clear()
    fits.stop_at = None
    resumed = evaluate(dataset, NONE_LR, CFG, tmp_path)
    assert len(fits) == 43                                 # 50 - 7 već gotovih
    assert_same_results(resumed, uninterrupted)

    fits.clear()
    pd.testing.assert_frame_equal(evaluate(dataset, NONE_LR, CFG, tmp_path), resumed, check_exact=True)
    assert fits == []


def test_quick_check_is_the_beginning_of_the_full_run(dataset, tmp_path, fits):
    quick = evaluate(dataset, NONE_LR, with_repeats(2), tmp_path)
    full = evaluate(dataset, NONE_LR, CFG, tmp_path)
    assert (len(quick), len(full), len(fits)) == (10, 50, 50)
    assert_same_results(full.head(10), quick)

    assert_same_results(evaluate(dataset, NONE_LR, with_repeats(2), tmp_path), quick)   # ne vraća višak redaka


CHANGES = {
    "seed": lambda d, cfg: (d, {**cfg, "seed": 7}),
    "hiperparametri": lambda d, cfg: (d, {**cfg, "models": {**cfg["models"], "lr": {"C": 1e-3}}}),
    "prag": lambda d, cfg: (d, {**cfg, "threshold": {**cfg["threshold"], "scoring": "recall"}}),
    "broj preklopa": lambda d, cfg: (d, {**cfg, "cv": {**cfg["cv"], "n_splits": 4}}),
    "metrike": lambda d, cfg: (d, {**cfg, "metrics": ["mcc"]}),
    # E2: isto ime skupa, ali drugi poduzorak
    "značajke": lambda d, cfg: (replace(d, X=d.X.sample(frac=1, random_state=1).reset_index(drop=True)), cfg),
    "oznake": lambda d, cfg: (replace(d, y=d.y[::-1]), cfg),
}


@pytest.mark.parametrize("change", CHANGES)
def test_old_partial_results_are_not_reused_after_a_change(change, dataset, tmp_path):
    config, cfg = Configuration("threshold" if change == "prag" else "none", "lr"), with_repeats(1)
    evaluate(dataset, config, cfg, tmp_path)

    dataset, cfg = CHANGES[change](dataset, cfg)
    assert_same_results(evaluate(dataset, config, cfg, tmp_path), evaluate(dataset, config, cfg))
