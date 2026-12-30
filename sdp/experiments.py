"""Pokretanje eksperimenata: sve konfiguracije na svim skupovima, paralelno."""

from __future__ import annotations

import time
from dataclasses import replace
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import DATA_PROCESSED, RESULTS, load_config
from .data import Dataset, load_processed, selected_datasets
from .evaluate import evaluate
from .methods import configurations


def run_e1(cfg: dict | None = None, datasets: list[str] | None = None, n_repeats: int | None = None,
           n_jobs: int = -1, data_dir: Path = DATA_PROCESSED, results_dir: Path = RESULTS) -> pd.DataFrame:
    """E1 (RQ1): svaka konfiguracija na svakom odabranom skupu; vraća sažetak po skupu i konfiguraciji.

    ``datasets`` i ``n_repeats`` su za brzu provjeru. Tada se ``e1_*.csv`` ne zapisuju, da nepotpuni
    rezultati ne bi zamijenili prave, a gotove preklope poslije preuzima puno izvođenje.
    """
    cfg = cfg or load_config()
    quick = datasets is not None or n_repeats is not None
    names = selected_datasets(results_dir) if datasets is None else datasets
    return _run("e1", [load_processed(name, data_dir) for name in names], cfg, n_repeats, n_jobs, results_dir, quick)


def run_e2(cfg: dict | None = None, datasets: list[str] | None = None, n_repeats: int | None = None,
           n_jobs: int = -1, data_dir: Path = DATA_PROCESSED, results_dir: Path = RESULTS) -> pd.DataFrame:
    """E2 (RQ2): sve metode uz jedan klasifikator na poduzorcima s kontroliranim IR-om.

    Vraća sažetak po poduzorku (skup, IR, seed) i konfiguraciji. ``datasets`` i ``n_repeats`` kao u ``run_e1``.
    """
    cfg = cfg or load_config()
    quick = datasets is not None or n_repeats is not None
    e2 = cfg["e2"]
    cfg = {**cfg, "classifiers": [e2["classifier"]], "cv": e2["cv"]}
    names = e2["datasets"] if datasets is None else datasets
    samples = [subsample(dataset, ir, sample_seed, cfg)
               for dataset in (load_processed(name, data_dir) for name in names)
               for ir in e2["ir_levels"] for sample_seed in range(e2["n_seeds"])]
    return _run("e2", samples, cfg, n_repeats, n_jobs, results_dir, quick)


def subsample(dataset: Dataset, ir: int, sample_seed: int, cfg: dict) -> Dataset:
    """Poduzorak za E2: ``n_clean`` ispravnih i ``n_clean / ir`` neispravnih modula.

    Uz isti ``sample_seed`` ispravni su moduli isti za svaki IR, a neispravni za veći IR podskup su onih za
    manji. Tako se između dva IR-a mijenja samo broj neispravnih, a ne i izbor modula.
    """
    rng = np.random.default_rng([cfg["seed"], sample_seed])
    clean, defective = (rng.permutation(np.flatnonzero(dataset.y == label)) for label in (0, 1))
    n_clean = cfg["e2"]["n_clean"]
    n_defective = n_clean // ir
    if len(clean) < n_clean or len(defective) < n_defective:
        raise ValueError(f"{dataset.name}: za IR {ir} treba {n_clean} ispravnih i {n_defective} neispravnih "
                         f"modula, a ima ih {len(clean)} i {len(defective)}")
    rows = np.concatenate([clean[:n_clean], defective[:n_defective]])
    return replace(dataset, X=dataset.X.iloc[rows], y=dataset.y[rows],
                   labels={"ir": ir, "sample_seed": sample_seed})


def _run(experiment: str, datasets: list[Dataset], cfg: dict, n_repeats: int | None, n_jobs: int,
         results_dir: Path, quick: bool) -> pd.DataFrame:
    """Zajednički dio eksperimenata: izvođenje, sažetak i zapis u ``<experiment>_folds.csv`` i ``_summary.csv``."""
    if n_repeats is not None:
        cfg = {**cfg, "cv": {**cfg["cv"], "n_repeats": n_repeats}}
    folds = _run_parallel(datasets, cfg, results_dir / "partial", n_jobs)
    summary = summarize(folds)
    if quick:
        print(f"Brza provjera: results/{experiment}_*.csv nisu promijenjeni.")
    else:
        folds.to_csv(results_dir / f"{experiment}_folds.csv", index=False)
        summary.to_csv(results_dir / f"{experiment}_summary.csv", index=False)
        print(f"Rezultati: results/{experiment}_folds.csv i results/{experiment}_summary.csv")
    return summary


def _run_parallel(datasets: list[Dataset], cfg: dict, partial_dir: Path, n_jobs: int) -> pd.DataFrame:
    """Paralelno izvodi parove (skup, konfiguracija); retci su poredani kao ``datasets``."""
    configs = configurations(cfg)
    # Najveći skupovi idu prvi, da na kraju jedan dugi posao ne drži ostale jezgre praznima.
    by_size = sorted(range(len(datasets)), key=lambda i: datasets[i].n_modules, reverse=True)
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(evaluate)(datasets[i], config, cfg, partial_dir) for i in by_size for config in configs)

    start = time.perf_counter()
    frames = {}                                # po rednom broju, jer u E2 više poduzoraka ima isto ime
    for n_done, i in enumerate(by_size, start=1):
        frames[i] = list(islice(results, len(configs)))
        title = " ".join([datasets[i].name, *(f"{label}={value}" for label, value in datasets[i].labels.items())])
        print(f"[{n_done}/{len(datasets)}] {title} gotov, proteklo {time.perf_counter() - start:.0f} s", flush=True)
    return pd.concat([frame for i in range(len(datasets)) for frame in frames[i]], ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Srednja vrijednost i standardna devijacija metrika po preklopima.

    Jedan redak po skupu i konfiguraciji, a u E2 po poduzorku (skup, IR, seed) i konfiguraciji.
    """
    labels = [column for column in ("dataset", "corpus", "ir", "sample_seed", "config", "method", "classifier")
              if column in folds]
    summary = folds.drop(columns=["repeat", "fold"]).groupby(labels, sort=False).agg(["mean", "std"])
    summary.columns = [f"{column}_{statistic}" for column, statistic in summary.columns]
    return summary.reset_index()
