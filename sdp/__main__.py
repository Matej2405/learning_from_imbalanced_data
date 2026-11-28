"""Ulazna točka: python -m sdp <naredba>."""

import argparse
import sys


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


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sdp",
        description="Eksperimenti s učenjem na neuravnoteženim podacima u predikciji neispravnih modula.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data", help="preuzmi i pripremi skupove podataka").set_defaults(func=cmd_data)
    for name, help_text in [
        ("e1", "pokreni eksperiment E1 (usporedba metoda)"),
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
