"""Preuzimanje, učitavanje i čišćenje skupova podataka iz zbirke DefectData.

Zbirka: https://github.com/klainfo/DefectData (Tantithamthavorn i sur.), fiksirana na jedan commit.
Koriste se tri korpusa:

- ``mccabe``: NASA MDP (očišćena verzija), razina modula/funkcije, ARFF
- ``ck``: PROMISE / Jureczko, razina Java klase, 20 CK/OO metrika, CSV
- ``ambros``: AEEEM (D'Ambros i sur.), razina Java klase, 15 metrika procesa (promjene), CSV

Oznaka je binarna: 1 = modul ima barem jednu grešku (neispravan), 0 = ispravan.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

from .config import DATA_PROCESSED, DATA_RAW, RESULTS, load_config

EXTDATA = "inst/extdata"

# NASA skupovi u kojima se stupac oznake ne zove "Defective"
_MCCABE_LABELS = {"JM1": "label", "kc2": "problems"} | {f"ar{i}": "defects" for i in (1, 3, 4, 5, 6)}
_POSITIVE = {b"Y", b"yes", b"true", "Y", "yes", "true"}

CK_FEATURES = [
    "wmc", "dit", "noc", "cbo", "rfc", "lcom", "ca", "ce", "npm", "lcom3",
    "loc", "dam", "moa", "mfa", "cam", "ic", "cbm", "amc", "max_cc", "avg_cc",
]


@dataclass
class Dataset:
    name: str
    corpus: str
    X: pd.DataFrame
    y: np.ndarray
    labels: dict[str, int] = field(default_factory=dict)   # dodatni stupci u rezultatima (E2: ir, sample_seed)

    @property
    def n_modules(self) -> int:
        return len(self.y)

    @property
    def n_defective(self) -> int:
        return int(self.y.sum())


# ---------------------------------------------------------------- preuzimanje
def download(raw_dir: Path = DATA_RAW, cfg: dict | None = None, force: bool = False) -> Path:
    """Preuzme DefectData na fiksnom commitu. Vraća putanju do mape ``inst/extdata``."""
    cfg = cfg or load_config()
    repo = cfg["data"]["source_repo"].rstrip("/")
    commit = cfg["data"]["source_commit"]
    target = raw_dir / f"DefectData-{commit[:7]}"
    ext = target / EXTDATA
    if ext.exists() and not force:
        return ext
    if target.exists():
        shutil.rmtree(target)
    raw_dir.mkdir(parents=True, exist_ok=True)

    owner_repo = repo.split("github.com/")[1]
    url = f"https://codeload.github.com/{owner_repo}/zip/{commit}"
    try:
        print(f"Preuzimam {url}")
        with urllib.request.urlopen(url, timeout=120) as resp:
            data = resp.read()
        with zipfile.ZipFile(io.BytesIO(data)) as zf, tempfile.TemporaryDirectory() as tmp:
            zf.extractall(tmp)
            (inner,) = Path(tmp).iterdir()
            shutil.move(str(inner), target)
    except Exception as exc:  # npr. mreža bez pristupa codeload.github.com
        print(f"Zip nije dostupan ({exc}); pokušavam git.")
        target.mkdir(parents=True)
        run = lambda *a: subprocess.run(["git", "-C", str(target), *a], check=True, capture_output=True)
        run("init", "-q")
        run("remote", "add", "origin", repo)
        run("fetch", "-q", "--depth", "1", "origin", commit)
        run("checkout", "-q", "FETCH_HEAD")
    if not ext.exists():
        raise RuntimeError(f"Preuzimanje nije uspjelo: nema {ext}")
    return ext


# ---------------------------------------------------------------- učitavanje
def _read_mccabe(ext: Path, name: str):
    records, _ = arff.loadarff(ext / "terapromise" / "mccabe" / f"{name}.arff")
    df = pd.DataFrame(records)
    label = _MCCABE_LABELS.get(name, "Defective")
    y = df[label].isin(_POSITIVE).astype(int).to_numpy()
    return df.drop(columns=[label]), y


def _read_ck(ext: Path, name: str):
    df = pd.read_csv(ext / "terapromise" / "ck" / f"{name}.csv")
    y = (df["bug"] > 0).astype(int).to_numpy()
    return df[CK_FEATURES], y


def _read_ambros(ext: Path, name: str):
    df = pd.read_csv(ext / "ambros" / f"{name}.csv", sep=";", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    y = (pd.to_numeric(df["bugs"]) > 0).astype(int).to_numpy()
    features = df.columns[1:16]  # isti stupci kao u DefectData::loadData
    return df[features], y


_READERS = {"mccabe": _read_mccabe, "ck": _read_ck, "ambros": _read_ambros}


def list_datasets(ext: Path, corpora) -> list[tuple[str, str]]:
    folders = {"mccabe": ("terapromise/mccabe", ".arff"), "ck": ("terapromise/ck", ".csv"),
               "ambros": ("ambros", ".csv")}
    out = []
    for corpus in corpora:
        sub, suffix = folders[corpus]
        for p in sorted((ext / sub).glob(f"*{suffix}")):
            out.append((corpus, p.stem))
    return out


def clean(X: pd.DataFrame, y: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Pretvori u brojeve, ukloni duplikate i nekonzistentne retke.

    - stupci koji nisu brojčani ili su konstantni se uklanjaju
    - redovi s istim značajkama i različitom oznakom (nekonzistentni) se uklanjaju u potpunosti
    - preostali potpuni duplikati (iste značajke i oznaka) ostaju samo jednom
    Nedostajuće vrijednosti ostaju; popunjava ih imputacija unutar pipelinea (samo na treningu).
    """
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any()]
    X = X.loc[:, X.nunique(dropna=True) > 1]
    df = X.copy()
    df["__y"] = y
    feats = list(X.columns)
    n0 = len(df)
    label_counts = df.groupby(feats, dropna=False)["__y"].transform("nunique")
    inconsistent = int((label_counts > 1).sum())
    df = df[label_counts == 1]
    df = df.drop_duplicates()
    info = {"n_raw": n0, "n_inconsistent_removed": inconsistent,
            "n_duplicates_removed": n0 - inconsistent - len(df)}
    return df[feats].reset_index(drop=True), df["__y"].to_numpy(), info


def load_raw(ext: Path, corpus: str, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    return _READERS[corpus](ext, name)


# ---------------------------------------------------------------- priprema
def prepare(cfg: dict | None = None, raw_dir: Path = DATA_RAW, out_dir: Path = DATA_PROCESSED,
            results_dir: Path = RESULTS) -> pd.DataFrame:
    """Preuzme, očisti i spremi sve skupove; vrati tablicu karakteristika s oznakom odabira."""
    cfg = cfg or load_config()
    ext = download(raw_dir, cfg)
    sel = cfg["data"]["selection"]
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for corpus, name in list_datasets(ext, cfg["data"]["corpora"]):
        X_raw, y_raw = load_raw(ext, corpus, name)
        X, y, info = clean(X_raw, y_raw)
        n, d = len(y), int(y.sum())
        ratio = d / n if n else float("nan")
        selected = (n >= sel["min_modules"] and d >= sel["min_defective"]
                    and ratio < sel["max_defective_ratio"] and n <= sel["max_modules"])
        rows.append({
            "dataset": name, "corpus": corpus,
            "n_modules_raw": len(y_raw), "n_defective_raw": int(y_raw.sum()),
            "n_modules": n, "n_defective": d,
            "defective_ratio": round(ratio, 4),
            "ir": round((n - d) / d, 2) if d else float("inf"),
            "n_features": X.shape[1], **info, "selected": selected,
        })
        df = X.copy()
        df["defective"] = y
        df.to_csv(out_dir / f"{name}.csv", index=False)

    table = pd.DataFrame(rows).sort_values(["corpus", "dataset"]).reset_index(drop=True)
    table.to_csv(results_dir / "datasets.csv", index=False)
    return table


def load_processed(name: str, data_dir: Path = DATA_PROCESSED) -> Dataset:
    df = pd.read_csv(data_dir / f"{name}.csv")
    table = pd.read_csv(RESULTS / "datasets.csv").set_index("dataset")
    corpus = table.loc[name, "corpus"] if name in table.index else "?"
    y = df.pop("defective").to_numpy()
    return Dataset(name=name, corpus=corpus, X=df, y=y)


def selected_datasets(results_dir: Path = RESULTS) -> list[str]:
    table = pd.read_csv(results_dir / "datasets.csv")
    return table.loc[table["selected"], "dataset"].tolist()
