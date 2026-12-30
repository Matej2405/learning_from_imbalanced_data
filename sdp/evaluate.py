"""Vrednovanje konfiguracije ponovljenom stratificiranom unakrsnom validacijom."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from threadpoolctl import threadpool_limits

from .config import load_config
from .data import Dataset
from .methods import Configuration, build_model


def compute_metrics(y_true, y_pred, score) -> dict[str, float]:
    """Metrike za klasu 1 (neispravan); ``score`` je predviđena vjerojatnost te klase.

    Ako model nijedan modul ne proglasi neispravnim, MCC, preciznost i F1 su 0, a ne NaN.
    """
    return {
        "mcc": matthews_corrcoef(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, score),
        "roc_auc": roc_auc_score(y_true, score),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred),
    }


def folds(y: np.ndarray, cfg: dict):
    """Redom vraća (ponavljanje, preklop, trening, test).

    Podjele ovise samo o oznakama i glavnom seedu, pa su na istom skupu jednake za sve konfiguracije.
    """
    cv = RepeatedStratifiedKFold(**cfg["cv"], random_state=cfg["seed"])
    for i, (train, test) in enumerate(cv.split(np.zeros(len(y)), y)):
        yield *divmod(i, cfg["cv"]["n_splits"]), train, test


def evaluate(dataset: Dataset, config: Configuration, cfg: dict | None = None, partial_dir=None) -> pd.DataFrame:
    """Vrednuje jednu konfiguraciju na jednom skupu; jedan redak po preklopu.

    Uz ``partial_dir`` se nakon svakog preklopa sprema dotad izračunato, a gotovi se preklopi
    pri ponovnom pokretanju preskaču.
    """
    cfg = cfg or load_config()
    path = _partial_path(partial_dir, dataset, config, cfg) if partial_dir else None
    done = _load_partial(path)
    rows = []
    # Jedna nit po modelu: redoslijed jednako udaljenih susjeda u SMOTE-u ovisi o broju niti, pa bi
    # isti seed na računalu s drugim brojem jezgri dao druge brojeve. Paralelno se izvode konfiguracije.
    with threadpool_limits(limits=1):
        for repeat, fold, train, test in folds(dataset.y, cfg):
            if (repeat, fold) not in done:
                done[repeat, fold] = {
                    "dataset": dataset.name, "corpus": dataset.corpus, **dataset.labels,
                    "config": config.name, "method": config.method, "classifier": config.classifier or "-",
                    "repeat": repeat, "fold": fold,
                    **_evaluate_fold(build_model(config, cfg), dataset, train, test, cfg["metrics"]),
                }
                _save_partial(done, path)
            rows.append(done[repeat, fold])
    return pd.DataFrame(rows)


def _evaluate_fold(model, dataset: Dataset, train, test, metrics) -> dict[str, float]:
    X, y = dataset.X, dataset.y
    start = time.perf_counter()
    model.fit(X.iloc[train], y[train])
    fit_seconds = time.perf_counter() - start

    X_test = X.iloc[test]
    values = compute_metrics(y[test], model.predict(X_test), model.predict_proba(X_test)[:, 1])
    return {**{m: values[m] for m in metrics}, "fit_seconds": fit_seconds}


# ---------------------------------------------------------------- djelomični rezultati
def _partial_path(partial_dir, dataset: Dataset, config: Configuration, cfg: dict) -> Path:
    """Ime datoteke sadrži otisak podataka i postavki o kojima ovisi rezultat preklopa.

    Kad se promijeni npr. seed ili hiperparametar, otisak je drukčiji i kreće se ispočetka, pa se
    stari i novi rezultati ne mogu pomiješati. Broj ponavljanja nije u otisku: uz isti seed prva su
    ponavljanja uvijek ista, pa se brza provjera može nastaviti do punog izvođenja.
    """
    settings = [cfg["seed"], cfg["cv"]["n_splits"], cfg["models"], cfg["threshold"], cfg["metrics"]]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(dataset.X.to_numpy(dtype=float).tobytes())
    digest.update(dataset.y.tobytes())
    return Path(partial_dir) / dataset.name / f"{config.name}-{digest.hexdigest()[:8]}.csv"


def _load_partial(path: Path | None) -> dict[tuple[int, int], dict]:
    if path is None or not path.exists():
        return {}
    rows = pd.read_csv(path, float_precision="round_trip").to_dict("records")   # bez gubitka zadnje decimale
    return {(row["repeat"], row["fold"]): row for row in rows}


def _save_partial(done: dict, path: Path | None) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    pd.DataFrame(done.values()).to_csv(tmp, index=False)
    tmp.replace(path)                          # zamjena odjednom: prekid ne može ostaviti pola datoteke
