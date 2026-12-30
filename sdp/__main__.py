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
    from .experiments import run_e1

    def show(summary):
        means = summary.groupby("config")[["mcc_mean", "pr_auc_mean"]].mean()
        print("\nProsjek po skupovima:")
        print(means.sort_values("mcc_mean", ascending=False).to_string(float_format="{:.2f}".format))

    return run_experiment(run_e1, show, args)


def cmd_e2(args):
    from .experiments import run_e2

    def show(summary):
        for column, metric in [("mcc_mean", "MCC"), ("pr_auc_mean", "PR-AUC")]:
            means = summary.pivot_table(index="config", columns="ir", values=column, sort=False)
            print(f"\n{metric} po IR-u, prosjek po skupovima i seedovima:")
            print(means.to_string(float_format="{:z.2f}".format))      # z: nula bez predznaka

    return run_experiment(run_e2, show, args)


def run_experiment(run, show, args):
    """Zajednički dio naredbi ``e1`` i ``e2``; ``show`` ispisuje sažetak koji ``run`` vrati."""
    from .config import DATA_PROCESSED

    if not DATA_PROCESSED.exists():
        print("Podaci nisu pripremljeni. Prvo pokreni: python -m sdp data", file=sys.stderr)
        return 1
    start = time.perf_counter()
    show(run(datasets=args.datasets, n_repeats=args.n_repeats, n_jobs=args.n_jobs))
    print(f"\nTrajanje: {(time.perf_counter() - start) / 60:.1f} min")
    return 0


def dataset_names(command):
    """Tip opcije ``--datasets``: tipfeler se javlja odmah, a ne tek kad datoteka nedostaje."""
    def parse(text):
        from .config import load_config
        from .data import selected_datasets

        planned = selected_datasets() if command == "e1" else load_config()["e2"]["datasets"]
        names = [name.strip() for name in text.split(",")]
        unknown = [name for name in names if name not in planned]
        if unknown:
            raise argparse.ArgumentTypeError(f"nisu u planu za {command.upper()}: {', '.join(unknown)}")
        return names

    return parse


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m sdp",
        description="Eksperimenti s učenjem na neuravnoteženim podacima u predikciji neispravnih modula.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("data", help="preuzmi i pripremi skupove podataka").set_defaults(func=cmd_data)
    for name, func, help_text in [
        ("e1", cmd_e1, "pokreni eksperiment E1 (usporedba metoda)"),
        ("e2", cmd_e2, "pokreni eksperiment E2 (kontrolirani IR)"),
    ]:
        experiment = sub.add_parser(name, help=help_text)
        experiment.add_argument("--datasets", type=dataset_names(name), metavar="A,B",
                                help="brza provjera: samo ovi skupovi")
        experiment.add_argument("--n-repeats", type=int, metavar="N",
                                help="brza provjera: samo prvih N ponavljanja CV-a")
        experiment.add_argument("--n-jobs", type=int, default=-1, metavar="N",
                                help="broj procesa (zadano: sve jezgre)")
        experiment.set_defaults(func=func)
    for name, help_text in [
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
