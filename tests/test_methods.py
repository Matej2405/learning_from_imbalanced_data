"""Provjere metodoloških pravila koja ovise o konfiguracijama (vidi CLAUDE.md, pravila 1, 3, 4 i 6)."""

import numpy as np
import pandas as pd
import pytest
from imblearn import FunctionSampler
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedKFold

from sdp.config import load_config
from sdp.methods import Configuration, build_model, configurations

CFG = load_config()
ALL = configurations(CFG)
# Balansiranje ne ovisi o klasifikatoru, pa je za testove uzorkovanja dovoljna po jedna konfiguracija.
ONE_PER_METHOD = [c for c in ALL if c.classifier in ("lr", None)]


def by_name(config):
    return config.name


@pytest.fixture(scope="module")
def data():
    """400 modula, 60 neispravnih, klase se djelomično preklapaju, 2 % vrijednosti nedostaje."""
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, n_redundant=0,
                               weights=[0.85], flip_y=0, class_sep=1.5, random_state=0)
    assert np.bincount(y).tolist() == [340, 60]
    X[np.random.default_rng(0).random(X.shape) < 0.02] = np.nan
    return pd.DataFrame(X, columns=[f"m{i}" for i in range(6)]), y


@pytest.fixture(scope="module")
def split(data):
    X, y = data
    train, test = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
    return X.iloc[train], y[train], X.iloc[test], y[test]


# ---------------------------------------------------------------- popis konfiguracija
def test_plan_has_26_configurations():
    configs = configurations(CFG)
    names = [c.name for c in configs]

    assert len(names) == len(set(names)) == 26
    assert {"none+lr", "smote+rf", "threshold+gb"} <= set(names)
    # ansambli su modeli sami po sebi, ne kombiniraju se s klasifikatorima
    assert [c.name for c in configs if c.classifier is None] == ["balanced_rf", "easy_ensemble"]


@pytest.mark.parametrize("method, classifier", [
    ("smotee", "rf"),          # tipfeler ne smije tiho postati "bez balansiranja"
    ("smote", "svm"),
    ("smote", None),
    ("balanced_rf", "lr"),
])
def test_invalid_configuration_is_rejected(method, classifier):
    with pytest.raises(ValueError):
        Configuration(method, classifier)


# ---------------------------------------------------------------- pravilo 1: balansiranje samo na treningu
@pytest.mark.parametrize("config", ONE_PER_METHOD, ids=by_name)
def test_balancing_never_sees_test_fold(config, data):
    X, y = data
    X = X.assign(row_id=np.arange(len(y)))
    seen = []

    model = build_model(config, CFG)
    prefix = "estimator__" if config.method == "threshold" else ""
    sampler = model.get_params()[f"{prefix}balance"]

    def spy(X_fit, y_fit):
        seen.append(set(X_fit[:, -1].astype(int)))
        return (X_fit, y_fit) if sampler == "passthrough" else sampler.fit_resample(X_fit, y_fit)

    # špijun obavija pravi sampler; bez standardizacije row_id ostaje čitljiv
    model.set_params(**{f"{prefix}balance": FunctionSampler(func=spy), f"{prefix}scale": "passthrough"})

    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        seen.clear()
        model.fit(X.iloc[train], y[train])
        assert set.union(*seen) == set(train)          # cijeli trening i ništa drugo

        calls_in_fit = len(seen)
        assert len(model.predict(X.iloc[test])) == len(test)
        assert len(seen) == calls_in_fit               # u predikciji se ne uzorkuje


@pytest.mark.parametrize("config", ALL, ids=by_name)
def test_prediction_does_not_depend_on_other_test_rows(config, split):
    """Da se imputacija ili skaliranje računa i na testu, redak sam za sebe dao bi drugu vjerojatnost."""
    X_train, y_train, X_test, _ = split
    model = build_model(config, CFG).fit(X_train, y_train)

    together = model.predict_proba(X_test)[:5]
    alone = np.vstack([model.predict_proba(X_test.iloc[[i]]) for i in range(5)])
    np.testing.assert_allclose(alone, together, rtol=1e-9)


# ---------------------------------------------------------------- što metode rade s trening dijelom
@pytest.mark.parametrize("method, n_clean, n_defective, n_synthetic", [
    ("none", 340, 60, 0),
    ("class_weight", 340, 60, 0),
    ("ros", 340, 340, 0),                  # ponovljeni postojeći neispravni
    ("rus", 60, 60, 0),                    # odbačeni ispravni
    ("smote", 340, 340, 280),              # umjetni neispravni
    ("borderline_smote", 340, 340, 280),
])
def test_class_counts_after_balancing(method, n_clean, n_defective, n_synthetic, data):
    X, y = data
    steps = build_model(Configuration(method, "lr"), CFG)
    X_scaled = steps[:2].fit_transform(X)
    sampler = steps["balance"]
    X_bal, y_bal = (X_scaled, y) if sampler == "passthrough" else sampler.fit_resample(X_scaled, y)

    original = set(map(tuple, X_scaled))
    assert np.bincount(y_bal).tolist() == [n_clean, n_defective]
    assert sum(tuple(row) not in original for row in X_bal) == n_synthetic


def test_smote_tomek_removes_borderline_pairs_after_smote(data):
    X, y = data
    steps = build_model(Configuration("smote_tomek", "lr"), CFG)
    _, y_bal = steps["balance"].fit_resample(steps[:2].fit_transform(X), y)

    n_clean, n_defective = np.bincount(y_bal)
    assert n_clean == n_defective                      # svaki Tomekov par uklanja po jedan modul iz obje klase
    assert 300 < n_clean < 340


def test_borderline_smote_creates_samples_only_near_the_boundary():
    """Dvije skupine neispravnih: jedna među ispravnima (x ≈ 0), druga daleko od njih (x ≈ 100)."""
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(0, 1, (80, 2)), rng.normal(0, 1, (10, 2)), rng.normal(100, 1, (15, 2))])
    y = np.array([0] * 80 + [1] * 25)

    def synthetic_x(method):
        X_bal, _ = build_model(Configuration(method, "lr"), CFG)["balance"].fit_resample(X, y)
        return X_bal[len(X):, 0]

    assert synthetic_x("smote").max() > 90
    assert synthetic_x("borderline_smote").max() < 10


# ---------------------------------------------------------------- pravilo 3: sve se konfiguracije treniraju
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("config", ALL, ids=by_name)
def test_every_configuration_trains_and_beats_chance(config, split):
    X_train, y_train, X_test, y_test = split
    model = build_model(config, CFG).fit(X_train, y_train)

    proba = model.predict_proba(X_test)
    assert proba.shape == (len(y_test), 2)
    assert matthews_corrcoef(y_test, model.predict(X_test)) > 0.2       # slučajno pogađanje daje oko 0
    assert proba[y_test == 1, 1].mean() > proba[y_test == 0, 1].mean()  # stupac 1 = neispravan


@pytest.mark.parametrize("classifier", ["lr", "rf", "gb"])
def test_class_weight_changes_what_the_classifier_learns(classifier, split):
    X_train, y_train, X_test, _ = split
    plain, weighted = (build_model(Configuration(m, classifier), CFG).fit(X_train, y_train).predict_proba(X_test)[:, 1]
                       for m in ("none", "class_weight"))
    assert not np.allclose(plain, weighted)


# ---------------------------------------------------------------- pravilo 4: pomak praga
def test_threshold_moves_the_decision_but_not_the_probabilities(split):
    """Zato PR-AUC i ROC-AUC za ``threshold`` moraju biti jednaki onima za ``none``."""
    X_train, y_train, X_test, _ = split
    plain, tuned = (build_model(Configuration(m, "rf"), CFG).fit(X_train, y_train) for m in ("none", "threshold"))

    proba = plain.predict_proba(X_test)[:, 1]
    np.testing.assert_array_equal(tuned.predict_proba(X_test)[:, 1], proba)
    np.testing.assert_array_equal(tuned.predict(X_test), proba >= tuned.best_threshold_)
    assert tuned.best_threshold_ < 0.4                 # uz 15 % neispravnih prag 0,5 je previsok


def test_threshold_is_chosen_by_mcc_on_inner_folds_of_the_training_part(split):
    X_train, y_train, _, _ = split
    tuned = build_model(Configuration("threshold", "lr"), CFG).fit(X_train, y_train)
    pipeline = build_model(Configuration("none", "lr"), CFG)

    # isti postupak ručno: cijeli cjevovod se trenira na unutarnjem treningu, MCC se mjeri na ostatku
    inner = StratifiedKFold(5, shuffle=True, random_state=CFG["seed"])
    folds = []
    for fit, val in inner.split(X_train, y_train):
        proba = clone(pipeline).fit(X_train.iloc[fit], y_train[fit]).predict_proba(X_train.iloc[val])[:, 1]
        folds.append((y_train[val], proba))

    def mean_mcc(threshold):
        return np.mean([matthews_corrcoef(y, proba >= threshold) for y, proba in folds])

    best_by_hand = max(mean_mcc(t) for t in np.linspace(0.01, 0.99, 99))
    assert mean_mcc(tuned.best_threshold_) == pytest.approx(best_by_hand, abs=0.03)
    assert tuned.best_score_ == pytest.approx(best_by_hand, abs=0.03)


# ---------------------------------------------------------------- pravilo 6: seedovi
@pytest.mark.parametrize("config", ALL, ids=by_name)
def test_same_seed_gives_identical_probabilities(config, split):
    X_train, y_train, X_test, _ = split
    first, second = (build_model(config, CFG).fit(X_train, y_train).predict_proba(X_test) for _ in range(2))
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("config", ALL, ids=by_name)
def test_main_seed_reaches_every_component(config):
    params = build_model(config, {**CFG, "seed": 7}).get_params()
    seeds = {name: value for name, value in params.items() if name.endswith("random_state")}
    assert seeds and set(seeds.values()) == {7}, seeds


# ---------------------------------------------------------------- pošteni uvjeti za sve metode
def test_gradient_boosting_never_holds_out_training_data():
    """Zadano rano zaustavljanje pali se iznad 10 000 redaka i tada 10 % treninga odvoji za validaciju.
    Skup prop-1 tu granicu prijeđe samo nakon naduzorkovanja (6 409 -> 10 360 redaka), pa bi ROS i SMOTE
    učili iz manjeg dijela podataka nego ``none``."""
    X, y = make_classification(n_samples=6400, n_features=5, weights=[0.88], flip_y=0.05, random_state=0)
    assert len(y) < 10_000 < 2 * np.bincount(y)[0]

    for method in ("none", "ros"):
        model = build_model(Configuration(method, "gb"), CFG).fit(X, y)
        assert not model["classify"].do_early_stopping_, method
