"""Ulazna točka: python -m sdp <naredba>."""

import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sdp",
        description="Eksperimenti s učenjem na neuravnoteženim podacima u predikciji neispravnih modula.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("data", "preuzmi i pripremi skupove podataka"),
        ("e1", "pokreni eksperiment E1 (usporedba metoda)"),
        ("e2", "pokreni eksperiment E2 (kontrolirani IR)"),
        ("stats", "Friedmanov i Nemenyijev test"),
        ("plots", "grafovi za poster"),
        ("all", "cijeli postupak od podataka do grafova"),
    ]:
        sub.add_parser(name, help=help_text)

    args = parser.parse_args(argv)
    print(f"Naredba '{args.command}' još nije implementirana.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
