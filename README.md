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

Testovi, među ostalim i provjera da balansiranje nikad ne vidi testni preklop (oko pola minute):

```bash
pytest -q
```

Upute za pokretanje eksperimenata i ponavljanje rezultata dodaju se kako se implementacija razvija.

## Licenca

MIT, vidi [LICENSE](LICENSE).
