"""Ulazna točka: python -m sdp <naredba>."""

import argparse
import sys
import time


def cmd_data(args):
    from .data import prepare

    table = prepare()
    pd_opts = {"index": False}
    cols = ["dataset", "corpus", "n_modules", "n_defective", "defective_ratio", "ir", "selected"]
    print(table[cols].to_string(**pd_opts))
    sel = table[table["selected"]]
    print(f"\nUkupno skupova: {len(table)}, odabrano za eksperiment: {len(sel)}")
    print("Tablica: results/datasets.csv, podaci: data/processed/")
    return 0


def cmd_e1(args):
    from .config import DATA_PROCESSED
    from .experiments import run_e1

    if not DATA_PROCESSED.exists():
        print("Podaci nisu pripremljeni. Prvo pokreni: python -m sdp data", file=sys.stderr)
        return 1
    start = time.perf_counter()
    summary = run_e1(datasets=args.datasets, n_repeats=args.n_repeats, n_jobs=args.n_jobs)
    minutes = (time.perf_counter() - start) / 60

    means = summary.groupby("config")[["mcc_mean", "pr_auc_mean"]].mean().sort_values("mcc_mean", ascending=False)
    print("\nProsjek po skupovima:")
    print(means.to_string(float_format="{:.2f}".format))
    print(f"\nTrajanje: {minutes:.1f} min")
    return 0


def dataset_names(text):
    """Vrijednost opcije ``--datasets``; tipfeler se javlja odmah, a ne tek kad datoteka nedostaje."""
    from .data import selected_datasets

    names = [name.strip() for name in text.split(",")]
    unknown = [name for name in names if name not in selected_datasets()]
    if unknown:
        raise argparse.ArgumentTypeError(f"nisu među odabranim skupovima: {', '.join(unknown)}")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sdp",
        description="Eksperimenti s učenjem na neuravnoteženim podacima u predikciji neispravnih modula.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data", help="preuzmi i pripremi skupove podataka").set_defaults(func=cmd_data)
    e1 = sub.add_parser("e1", help="pokreni eksperiment E1 (usporedba metoda)")
    e1.add_argument("--datasets", type=dataset_names, metavar="A,B", help="brza provjera: samo ovi skupovi")
    e1.add_argument("--n-repeats", type=int, metavar="N", help="brza provjera: samo prvih N ponavljanja CV-a")
    e1.add_argument("--n-jobs", type=int, default=-1, metavar="N", help="broj procesa (zadano: sve jezgre)")
    e1.set_defaults(func=cmd_e1)
    for name, help_text in [
        ("e2", "pokreni eksperiment E2 (kontrolirani IR)"),
        ("stats", "Friedmanov i Nemenyijev test"),
        ("plots", "grafovi za poster"),
        ("all", "cijeli postupak od podataka do grafova"),
    ]:
        sub.add_parser(name, help=help_text).set_defaults(func=None)

    args = parser.parse_args(argv)
    if args.func is None:
        print(f"Naredba '{args.command}' još nije implementirana.", file=sys.stderr)
        return 1
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
