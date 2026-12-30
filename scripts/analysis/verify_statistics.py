"""Compare regenerated statistics with the paper archive, with explicit tolerances."""

import argparse
import json
from pathlib import Path
from math import isclose, isnan


def compare(expected, actual, path):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{path}: inconsistent keys: {sorted(expected.keys() ^ actual.keys())}")
        for key in expected:
            yield from compare(expected[key], actual[key], f"{path}/{key}")
    elif isinstance(expected, list) and isinstance(actual, list):
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            yield from compare(x, y, f"{path}/{i}")
    elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isnan(expected) and isnan(actual):
            return
        if not isclose(expected, actual, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{path}: {expected!r} != {actual!r}")
        yield abs(expected - actual)
    elif expected != actual:
        raise ValueError(f"{path}: {expected!r} != {actual!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("statistics", type=Path)
    args = parser.parse_args()
    errors = []
    skipped = []
    files = 0
    for result in sorted(args.statistics.glob("*.json")):
        source = args.archive / result.name
        if not source.exists():
            skipped.append(result.name)
            continue
        published = json.loads(source.read_text(encoding="utf-8"))
        current = json.loads(result.read_text(encoding="utf-8"))
        if result.name == "ssma_oracle.json" and "recovery_check" not in current:
            if "recovery_check" in published and not (args.archive / "tabpfn_scores.csv").exists():
                published.pop("recovery_check")
                skipped.append("SSMA recovery_check (missing tabpfn_scores.csv)")
        errors.extend(compare(published, current, result.name))
        files += 1
    if not errors:
        parser.error("No corresponding statistics to compare")
    print(f"{files} files, {len(errors)} numeric comparisons, maximum absolute error: {max(errors):.3g}")
    if skipped:
        print("Skipped:", ", ".join(skipped))


if __name__ == "__main__":
    main()
