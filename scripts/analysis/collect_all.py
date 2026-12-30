"""Consolidate evaluation metrics from one experiment, retaining all splits."""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--selections", action="store_true")
    args = parser.parse_args()
    kind = "selections" if args.selections else "evaluations"
    files = sorted((args.experiment / "data" / "raw" / kind).glob("*.csv"))
    if not files:
        parser.error(f"No {kind} CSVs in {args.experiment}")
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if not args.selections:
        data = data[data.metric.isin(["AUC", "ACC", "F1", "BalACC"])]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"{len(files)} files, {len(data)} rows written to {args.out}")


if __name__ == "__main__":
    main()
