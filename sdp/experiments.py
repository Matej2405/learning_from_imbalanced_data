"""Pokretanje eksperimenata: sve konfiguracije na svim skupovima, paralelno."""

from __future__ import annotations

import time
from itertools import islice
from pathlib import Path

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
    if datasets is None:
        datasets = selected_datasets(results_dir)
    if n_repeats is not None:
        cfg = {**cfg, "cv": {**cfg["cv"], "n_repeats": n_repeats}}

    folds = _run_parallel([load_processed(name, data_dir) for name in datasets], cfg, results_dir / "partial", n_jobs)
    summary = summarize(folds)
    if quick:
        print("Brza provjera: results/e1_*.csv nisu promijenjeni.")
    else:
        folds.to_csv(results_dir / "e1_folds.csv", index=False)
        summary.to_csv(results_dir / "e1_summary.csv", index=False)
        print("Rezultati: results/e1_folds.csv i results/e1_summary.csv")
    return summary


def _run_parallel(datasets: list[Dataset], cfg: dict, partial_dir: Path, n_jobs: int) -> pd.DataFrame:
    """Paralelno izvodi parove (skup, konfiguracija); retci su poredani kao ``datasets``."""
    configs = configurations(cfg)
    # Najveći skupovi idu prvi, da na kraju jedan dugi posao ne drži ostale jezgre praznima.
    by_size = sorted(datasets, key=lambda dataset: dataset.n_modules, reverse=True)
    results = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(evaluate)(dataset, config, cfg, partial_dir) for dataset in by_size for config in configs)

    start = time.perf_counter()
    frames = {}
    for i, dataset in enumerate(by_size, start=1):
        frames[dataset.name] = list(islice(results, len(configs)))
        print(f"[{i}/{len(datasets)}] {dataset.name} gotov, proteklo {time.perf_counter() - start:.0f} s", flush=True)
    return pd.concat([frame for dataset in datasets for frame in frames[dataset.name]], ignore_index=True)


def summarize(folds: pd.DataFrame) -> pd.DataFrame:
    """Srednja vrijednost i standardna devijacija metrika po preklopima, za svaki skup i konfiguraciju."""
    labels = ["dataset", "corpus", "config", "method", "classifier"]
    summary = folds.drop(columns=["repeat", "fold"]).groupby(labels, sort=False).agg(["mean", "std"])
    summary.columns = [f"{column}_{statistic}" for column, statistic in summary.columns]
    return summary.reset_index()
