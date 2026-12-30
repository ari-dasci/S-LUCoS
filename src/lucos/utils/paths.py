import sys
from pathlib import Path

# Source checkouts keep YAML files and benchmark metadata at the repository root.
# Wheels install the same files in the interpreter's shared-data directory.
source_root = Path(__file__).resolve().parents[3]
editable = (source_root / "src/lucos/utils/paths.py").resolve() == Path(__file__).resolve()
project_folder = source_root if editable else Path.cwd()
resource_folder = source_root if editable else Path(sys.prefix) / "share" / "lucos"
results_folder = project_folder / "results"
artifacts_folder = project_folder / "artifacts"


def lucos_experiment_data_folder(experiment_id):
    """Canonical data folder for one LUCoS experiment ID."""
    identifier = str(experiment_id).strip().lower()
    if not identifier or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for char in identifier):
        raise ValueError(f"Invalid LUCoS experiment ID: {experiment_id!r}")
    return artifacts_folder / "experiments" / f"lucos_{identifier}" / "data"


outputs_folder = project_folder / "outputs"

log_folder = outputs_folder / "logs"
datasets_folder = resource_folder / "datasets"
legacy_ckpt_folder = project_folder / "checkpoints"
ckpt_folder = artifacts_folder / "experiments" / "unsupervised_context_selection" / "data" / "checkpoints"
config_path = resource_folder / "config"
tabpfn_ckpt_folder = legacy_ckpt_folder / "tabpfn_checkpoints"

undersampling_ckpt_folder = ckpt_folder / "Undersampling"
