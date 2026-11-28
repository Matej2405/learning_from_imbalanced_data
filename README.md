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

Detaljne upute za preuzimanje podataka, pokretanje eksperimenata i ponavljanje rezultata
dodaju se kako se implementacija razvija.

## Licenca

MIT, vidi [LICENSE](LICENSE).
