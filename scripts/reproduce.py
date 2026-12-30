"""Rebuild the LUCoS tables and figures from archived metric and selection files."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="directory with the archived CSV.GZ files")
    parser.add_argument("--out", type=Path, default=Path("artifacts/paper"))
    args = parser.parse_args()
    data = args.data.resolve()
    out = args.out.resolve()
    if not data.is_dir():
        parser.error(f"Missing metrics directory: {data}")
    scripts = Path(__file__).resolve().parent / "analysis"
    env = dict(
        os.environ,
        LUCOS_DATA=str(data),
        LUCOS_PAPER=str(out),
        LUCOS_SUMMARIES=str(out / "statistics"),
        PYTHONUTF8="1",
    )

    def run(script, *params):
        subprocess.run([sys.executable, str(scripts / f"{script}.py"), *params], env=env, check=True)

    run("paper_stats")
    for model, evaluator in [("tabicl", "TabICLv2"), ("tabfm", "TabFM")]:
        expected = "130" if model == "tabicl" else "129"
        flags = [] if model == "tabicl" else ["--impute-failed"]
        run("cross_model", data / f"allmetrics_{model}_final.csv.gz", evaluator, expected, *flags)
        run(
            "cross_model",
            data / f"allmetrics_{model}_large_final.csv.gz",
            evaluator,
            "129",
            "--impute-failed",
            "--large",
        )
    for script in (
        "ssma_oracle_analysis",
        "fig_ssma_oracle",
        "coverage_analysis",
        "outlier_h2_analysis",
        "dataset_table",
        "fig_cross_model",
        "paper_tables",
    ):
        run(script)


if __name__ == "__main__":
    main()
