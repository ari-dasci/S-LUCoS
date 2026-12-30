"""Run a paper stage over one or several datasets, repeats and folds."""

import argparse
import json
import subprocess
import sys

from omegaconf import OmegaConf
from lucos.utils.paths import config_path, project_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=sorted(p.stem for p in config_path.glob("*.yaml")))
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--repeats", type=int, nargs="+")
    parser.add_argument("--folds", type=int, nargs="+")
    parser.add_argument("--override", action="append", default=[], help="Hydra key=value override")
    parser.add_argument("--evaluator", help="Run one of the evaluators configured for this stage")
    args = parser.parse_args()
    if args.stage == "ssma_oracle" and any(v not in (None, [0]) for v in (args.repeats, args.folds)):
        parser.error("The SSMA reference is defined only for repeat 0 and fold 0")
    module = "encode" if args.stage == "encode" else "run"
    command = [
        sys.executable,
        "-m",
        "lucos.unsupervised_context_selection." + module,
        "--config-name",
        args.stage,
    ]
    for key, values in (("dataset_names", args.datasets), ("repeats", args.repeats), ("folds", args.folds)):
        if values:
            command.append(f"benchmark.{key}=[{','.join(map(str, values))}]")
    if args.evaluator:
        config = OmegaConf.load(config_path / f"{args.stage}.yaml")
        options = {spec.target.split(".")[-1]: spec for spec in config.get("evaluation", [])}
        if args.evaluator not in options:
            parser.error(f"Choose an evaluator from {sorted(options)} for {args.stage}")
        params = OmegaConf.to_container(options[args.evaluator], resolve=True)
        formatted = ",".join(
            f"{key}:{json.dumps(value)}" for key, value in params.get("params", {}).items()
        )
        command.append(f"evaluation=[{{target:{params['target']},params:{{{formatted}}}}}]")
        command.append(f"experiment.exp_id={config.experiment.exp_id}_{args.evaluator.lower()}")
    subprocess.run(command + args.override, check=True, cwd=project_folder)


if __name__ == "__main__":
    main()
