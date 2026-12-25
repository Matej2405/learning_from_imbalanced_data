"""Konfiguracije eksperimenta: metoda balansiranja × klasifikator.

Svaka konfiguracija je isti cjevovod:

    imputacija → standardizacija → balansiranje → klasifikator

Cijeli se trenira samo na trening dijelu preklopa. ``Pipeline`` iz imbalanced-learna uzorkovanje
primjenjuje u ``fit``, a u ``predict`` ga preskače, pa testni preklop zadržava izvorni omjer klasa.
"""

from __future__ import annotations

from dataclasses import dataclass

from imblearn.combine import SMOTETomek
from imblearn.ensemble import BalancedRandomForestClassifier, EasyEnsembleClassifier
from imblearn.over_sampling import SMOTE, BorderlineSMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.preprocessing import StandardScaler

from .config import load_config

SAMPLERS = {
    "ros": RandomOverSampler,
    "rus": RandomUnderSampler,
    "smote": SMOTE,
    "borderline_smote": BorderlineSMOTE,
    "smote_tomek": SMOTETomek,
}
CLASSIFIERS = {
    "lr": LogisticRegression,
    "rf": RandomForestClassifier,
    "gb": HistGradientBoostingClassifier,
}
ENSEMBLES = {
    "balanced_rf": BalancedRandomForestClassifier,
    "easy_ensemble": EasyEnsembleClassifier,
}
METHODS = {"none", "class_weight", "threshold", *SAMPLERS, *ENSEMBLES}


@dataclass(frozen=True)
class Configuration:
    """Jedna opcija iz plana; ``classifier`` je None kod samostalnih ansambala."""

    method: str
    classifier: str | None = None

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Nepoznata metoda: {self.method!r}")
        if self.classifier not in ({None} if self.method in ENSEMBLES else CLASSIFIERS):
            raise ValueError(f"Metoda {self.method!r} ne ide uz klasifikator {self.classifier!r}")

    @property
    def name(self) -> str:
        return f"{self.method}+{self.classifier}" if self.classifier else self.method


def configurations(cfg: dict | None = None) -> list[Configuration]:
    """Sve kombinacije iz postavki: 8 metoda × 3 klasifikatora + 2 samostalna ansambla = 26."""
    cfg = cfg or load_config()
    out = []
    for method in cfg["methods"]:
        classifiers = [None] if method in ENSEMBLES else cfg["classifiers"]
        out += [Configuration(method, clf) for clf in classifiers]
    return out


def build_model(config: Configuration, cfg: dict | None = None):
    """Netrenirani model za konfiguraciju; ima ``fit``, ``predict`` i ``predict_proba``."""
    cfg = cfg or load_config()
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),           # prije balansiranja jer SMOTE traži susjede po udaljenosti
        ("balance", _sampler(config, cfg)),
        ("classify", _classifier(config, cfg)),
    ])
    if config.method == "threshold":
        return _tune_threshold(pipeline, cfg)
    return pipeline


def _sampler(config: Configuration, cfg: dict):
    if config.method not in SAMPLERS:
        return "passthrough"
    return SAMPLERS[config.method](random_state=cfg["seed"])


def _classifier(config: Configuration, cfg: dict):
    if config.method in ENSEMBLES:             # ansambli sami poduzorkuju podatke za svaki svoj član
        return ENSEMBLES[config.method](random_state=cfg["seed"], **cfg["models"][config.method])
    params = dict(cfg["models"][config.classifier])
    if config.method == "class_weight":
        params["class_weight"] = "balanced"
    return CLASSIFIERS[config.classifier](random_state=cfg["seed"], **params)


def _tune_threshold(pipeline: Pipeline, cfg: dict) -> TunedThresholdClassifierCV:
    """Umjesto praga 0,5 uzmi prag s najvećim MCC-om u unutarnjoj CV na trening dijelu.

    Omata se cijeli cjevovod, a ne samo klasifikator, da ni standardizacija ne vidi unutarnji
    validacijski preklop.
    """
    seed, tuning = cfg["seed"], cfg["threshold"]
    inner_cv = StratifiedKFold(tuning["inner_splits"], shuffle=True, random_state=seed)
    return TunedThresholdClassifierCV(pipeline, scoring=tuning["scoring"], cv=inner_cv, random_state=seed)
