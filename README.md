# Learning from imbalanced data — predikcija neispravnih programskih modula

Projekt iz kolegija **Strojno učenje** (Sveučilište u Rijeci, Tehnički fakultet, ak. god. 2026./2027.).
Tema 13: *Učenje na neuravnoteženim skupovima podataka*.

Autor: Matej Brodarac

## Problem

Predikcija neispravnih modula (*software defect prediction*, SDP) iz metrika koda označava
module koji će vjerojatno imati grešku, kako bi se testiranje usmjerilo na najrizičnije dijelove
sustava. Neispravnih modula obično je malo (0,7–40 %), pa klasifikatori uče većinsku klasu.

Projekt eksperimentalno uspoređuje tehnike za učenje na neuravnoteženim podacima:

- **RQ1:** Koje tehnike balansiranja poboljšavaju MCC i PR-AUC u odnosu na učenje bez balansiranja?
- **RQ2:** Kako se ta korist mijenja kad neuravnoteženost (IR = ispravni : neispravni) raste?

Hipoteze:

- **H1:** ansambli s poduzorkovanjem (EasyEnsemble, Balanced RF) postići će značajno veći MCC
  nego učenje bez balansiranja i sam SMOTE.
- **H2:** prednost balansiranja raste s IR-om, a pri IR < 4 nije statistički značajna.

## Status

Projekt je u izradi. Plan rada vodi se kroz [issueje](../../issues).

## Podaci

Skupovi dolaze iz javne zbirke [DefectData](https://github.com/klainfo/DefectData)
(Tantithamthavorn i sur.), fiksirane na commit `e65993d`. Koriste se tri korpusa:

| Korpus | Izvor | Razina | Značajke |
| --- | --- | --- | --- |
| `mccabe` | NASA MDP (očišćena verzija) | modul / funkcija | 21–39 statičkih metrika (McCabe, Halstead, LOC) |
| `ck` | PROMISE (Jureczko i Madeyski) | Java klasa | 20 CK/OO metrika (19 gdje je jedna konstantna) |
| `ambros` | AEEEM (D'Ambros i sur.) | Java klasa | 15 metrika procesa (promjene koda) |

Modul je neispravan (oznaka 1) ako ima barem jednu prijavljenu grešku.

**Čišćenje** (`sdp/data.py`): uklanjaju se nebrojčani i konstantni stupci, redovi s istim
značajkama a različitom oznakom te duplikati. Duplikati bi inače mogli završiti i u treningu i
u testu, što bi napuhalo rezultate. Najviše ih je u skupovima `prop-*`, npr. `prop-1` pada s
18 471 na 8 011 modula.

**Kriteriji odabira** (`configs/experiment.yaml`):

- najmanje 100 modula, da 5-struka CV ima smisla;
- najmanje 20 neispravnih modula, tj. barem 4 po preklopu;
- udio neispravnih manji od 50 %, tako da su neispravni stvarno manjinska klasa;
- najviše 10 000 modula, radi izvedivosti na laptopu.

Od 93 skupa u ta tri korpusa kriterije zadovoljava **50 skupova** (12 NASA, 34 PROMISE,
4 AEEEM). Na Posteru 1 najavljeno je oko 30. Razlika je posljedica toga što su kriteriji
primijenjeni na cijelu zbirku umjesto na unaprijed odabran popis. Više skupova povećava snagu
Friedmanova testa, a trajanje eksperimenta ostaje prihvatljivo. Medijan IR-a odabranih skupova
je 4,37, udio neispravnih ide od 2,3 % (MC1) do 49 % (xalan-2.5).

Potpuna tablica: [`results/datasets.csv`](results/datasets.csv).

## Metode

Uspoređuje se 26 konfiguracija: 8 metoda × 3 klasifikatora (logistička regresija `lr`, random forest
`rf`, gradient boosting `gb`) i 2 ansambla koja su modeli sama po sebi. Kod je u `sdp/methods.py`.

| Oznaka | Metoda | Što radi |
| --- | --- | --- |
| `none` | bez balansiranja | polazna točka za usporedbu |
| `ros` | nasumično naduzorkovanje | ponavlja neispravne module do omjera 1 : 1 |
| `rus` | nasumično poduzorkovanje | odbacuje ispravne module do omjera 1 : 1 |
| `smote` | SMOTE | stvara umjetne neispravne module između postojećih i njihovih susjeda |
| `borderline_smote` | Borderline-SMOTE | kao SMOTE, ali samo oko modula uz granicu klasa |
| `smote_tomek` | SMOTE + Tomekovi parovi | nakon SMOTE-a uklanja parove najbližih susjeda iz različitih klasa |
| `class_weight` | težine klasa | pogreška na rjeđoj klasi više košta, podaci se ne mijenjaju |
| `threshold` | pomak praga | umjesto 0,5 uzima prag s najvećim MCC-om |
| `balanced_rf` | Balanced Random Forest | svako stablo uči iz uravnoteženog poduzorka |
| `easy_ensemble` | EasyEnsemble | AdaBoost na 10 uravnoteženih poduzoraka |

Svaka konfiguracija je jedan cjevovod: imputacija medijanom → standardizacija → balansiranje →
klasifikator. Cijeli se trenira samo na trening dijelu preklopa, a testni preklop zadržava izvorni
omjer klasa. Prag se bira unutarnjom 5-strukom CV, također samo na trening dijelu.

Hiperparametri su u `configs/experiment.yaml`, isti su za sve metode i ne ugađaju se, jer se
uspoređuju metode balansiranja, a ne klasifikatori.

**Ograničenje:** `rus` + `gb` na skupovima `ant-1.3` i `ar4` (po 20 neispravnih modula) ne može ništa
naučiti. Nakon poduzorkovanja ostaju 32 modula, a list stabla mora ih imati barem 20, pa je MCC 0.

## Vrednovanje

Koristi se stratificirana 5-struka unakrsna validacija ponovljena 10 puta (`sdp/evaluate.py`), dakle
50 preklopa po skupu i konfiguraciji. Na istom skupu sve konfiguracije koriste iste podjele, pa su
usporedbe uparene.

Glavna je metrika MCC, uz PR-AUC (*average precision*), ROC-AUC, odziv, preciznost i F1. Pozitivna je
klasa neispravan modul. Ako model nijedan modul ne proglasi neispravnim, MCC, preciznost i F1 su 0.

Rezultati su u dugom formatu, jedan redak po preklopu: `dataset`, `corpus`, `config`, `method`,
`classifier` (`-` kod ansambala), `repeat` (0–9), `fold` (0–4), metrike i `fit_seconds` (trajanje treniranja).

**Nastavak prekinutog izvođenja.** Nakon svakog preklopa rezultat se sprema u `results/partial/`, a
gotovi se preklopi pri ponovnom pokretanju preskaču. Kad se promijene podaci, seed ili hiperparametri,
stari se rezultati ne koriste. Promjena samog koda metoda ne prepoznaje se, pa tada `results/partial/`
treba obrisati.

**Ponovljivost.** Isti seed na istom računalu daje iste brojeve, bez obzira na broj jezgri. Na drugom
procesoru moguća su mala odstupanja, najprije kod metoda sa SMOTE-om: kad su dva susjeda jednako
udaljena, o zaokruživanju ovisi koji će biti odabran.

## Eksperiment E1

E1 odgovara na RQ1: svih 26 konfiguracija vrednuje se na svih 50 skupova (`sdp/experiments.py`).

| Datoteka | Sadržaj |
| --- | --- |
| [`results/e1_folds.csv`](results/e1_folds.csv) | svi preklopi: 50 skupova × 26 konfiguracija × 50 preklopa = 65 000 redaka |
| [`results/e1_summary.csv`](results/e1_summary.csv) | srednja vrijednost (`_mean`) i standardna devijacija (`_std`) po skupu i konfiguraciji, 1300 redaka |

**Trajanje i hardver.** Izračun je trajao 23 minute na laptopu s procesorom Apple M1 Pro (10 jezgri,
32 GB RAM-a, macOS 27.0, Python 3.14). Zbrojeno treniranje traje oko 3,5 sata jedne jezgre, pa na
računalu s 4 jezgre slične brzine treba računati na oko sat vremena. `fit_seconds` je izmjeren dok su
radile sve jezgre, pa služi samo za grubu usporedbu metoda.

## Eksperiment E2

E2 odgovara na RQ2: metode se uspoređuju na istim skupovima uz pet zadanih razina IR-a. Koriste se `JM1`,
`PC5`, `prop-4` i `prop-5`, koji imaju dovoljno neispravnih modula za sve razine. Iz svakog se nasumično
uzima 800 ispravnih i 800 / IR neispravnih modula:

| IR | 2 | 5 | 10 | 20 | 40 |
| --- | --- | --- | --- | --- | --- |
| neispravnih modula | 400 | 160 | 80 | 40 | 20 |

To se ponavlja s 5 seedova, pa je poduzoraka ukupno 100. Na svakom se vrednuje random forest sa svih
8 metoda te Balanced Random Forest i EasyEnsemble, 5-strukom CV ponovljenom 2 puta. Poduzorkovanje samo
određuje skup i radi se prije CV-a, a balansiranje i dalje samo na trening dijelu preklopa.

Uz isti seed ispravni su moduli isti za svaki IR, a neispravni za veći IR podskup su onih za manji. Zato
razlika između dva IR-a nije posljedica drukčijeg izbora modula.

| Datoteka | Sadržaj |
| --- | --- |
| [`results/e2_folds.csv`](results/e2_folds.csv) | svi preklopi: 100 poduzoraka × 10 konfiguracija × 10 preklopa = 10 000 redaka; uz stupce iz E1 još `ir` i `sample_seed` (0–4) |
| [`results/e2_summary.csv`](results/e2_summary.csv) | srednja vrijednost i standardna devijacija po poduzorku i konfiguraciji, 1000 redaka |

**Ograničenja.** S IR-om ne raste samo neravnoteža, nego pada i broj neispravnih modula (s 400 na 20), pa E2
ne može razdvojiti ta dva učinka. Poduzorci istog skupa usto se preklapaju, najviše uz IR 2: u `prop-4` svaki
uzima 400 od 419 neispravnih modula. Pet seedova zato nije isto što i pet nezavisnih skupova.

**Trajanje.** Izračun je trajao 5 minuta na istom laptopu kao E1. Zbrojeno treniranje traje oko 45 minuta
jedne jezgre, pa na računalu s 4 jezgre slične brzine treba računati na dvanaestak minuta.

## Struktura

```
configs/        postavke eksperimenta (seedovi, metode, klasifikatori, kriteriji odabira skupova)
sdp/            Python paket: podaci, metode, vrednovanje, eksperimenti, statistika, grafovi
tests/          testovi (npr. da balansiranje ne dira testni preklop)
data/           preuzeti i obrađeni podaci (nije u gitu, generira se)
results/        rezultati eksperimenata (CSV)
figures/        grafovi za poster
```

## Pokretanje

Potreban je Python 3.11 ili noviji.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Preuzimanje i priprema podataka (traje nekoliko sekundi):

```bash
python -m sdp data
```

Testovi, među ostalim i provjera da balansiranje nikad ne vidi testni preklop (oko minutu):

```bash
pytest -q
```

Eksperiment E1 (23 minute na 10 jezgri):

```bash
python -m sdp e1
```

Eksperiment E2 (5 minuta na 10 jezgri):

```bash
python -m sdp e2
```

Za brzu provjeru na malom uzorku mogu se zadati skupovi i broj ponavljanja. Rezultati u `results/e1_*.csv` i
`results/e2_*.csv` tada se ne mijenjaju:

```bash
python -m sdp e1 --datasets JM1,kc2 --n-repeats 1
python -m sdp e2 --datasets prop-4 --n-repeats 1
```

Upute za statistiku i grafove dodaju se kako se implementacija razvija.

## Licenca

MIT, vidi [LICENSE](LICENSE).
