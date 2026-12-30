"""Search SSMA subsets for the supervised TabArena comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from lucos.SSMA.selection import budget_select
from lucos.utils.dataset import Benchmark
from lucos.utils.paths import config_path
from omegaconf import OmegaConf


class TabPFNEvaluator:
    """Validation AUC with two TabPFN-2.5 estimators, as in the original sweep."""

    def __init__(self, x_val, y_val, device, categorical_features):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        self.x_val = x_val
        self.y_val = y_val
        self.clf = TabPFNClassifier.create_default_for_version(
            ModelVersion.V2_5,
            device=device,
            categorical_features_indices=categorical_features,
            n_estimators=2,
            ignore_pretraining_limits=True,
        )

    def score(self, X, y):
        # Candidates must cover each validation class.
        if len(np.unique(y)) < len(np.unique(self.y_val)):
            return 0.0
        self.clf.fit(X, y)
        probabilities = self.clf.predict_proba(self.x_val)
        if len(self.clf.classes_) == 2:
            return float(roc_auc_score(self.y_val, probabilities[:, 1]))
        return float(roc_auc_score(self.y_val, probabilities, multi_class="ovr", labels=self.clf.classes_))


def _scale_split(X_tr_all, y_tr_all, seed=42, val_size=0.2):
    """Apply the reference scaling and stratified validation split."""
    scaler = MinMaxScaler().fit(X_tr_all)
    X_tr_all = scaler.transform(X_tr_all)
    positions, val = train_test_split(
        np.arange(len(y_tr_all)), test_size=val_size, random_state=seed, shuffle=True, stratify=y_tr_all
    )
    return X_tr_all[positions], y_tr_all[positions], X_tr_all[val], y_tr_all[val], positions


def prepare_search(ds):
    """Use training-fold category codes and imputation, preserving task row order."""
    Xtr_all_df, ytr_all, _, _ = ds.get_data_of_split(fold=0, repeat=0)
    cat_idx = set(ds.categorical_features_indices)
    columns = {}
    for j, name in enumerate(Xtr_all_df.columns):
        col = Xtr_all_df[name]
        if j in cat_idx:
            vocab = sorted({str(value) for value in col.dropna()})
            codes = pd.Categorical(
                col.astype(object).map(str, na_action="ignore"), categories=vocab
            ).codes.astype(float)
            codes[codes < 0] = np.nan
            columns[name] = codes
        else:
            columns[name] = pd.to_numeric(col, errors="coerce")
    matrix = pd.DataFrame(columns, index=Xtr_all_df.index)
    matrix = matrix.fillna(matrix.mean()).fillna(0.0)
    return _scale_split(matrix.to_numpy(dtype=float), np.asarray(ytr_all))


def search(ds, device, seed=0, steps=400, evaluator=TabPFNEvaluator):
    X, y, X_val, y_val, positions = prepare_search(ds)
    if len(y_val) - 400 >= ds.num_classes:
        X_val, _, y_val, _ = train_test_split(
            X_val, y_val, train_size=400, random_state=seed, stratify=y_val
        )
    categorical_features = list(ds.categorical_features_indices)
    fitness = evaluator(X_val, y_val, device, categorical_features)
    result = {}
    for multiplier in (1, 2, 4):
        budget = multiplier * ds.num_classes
        if budget > len(y):
            raise ValueError(f"{ds.name}: budget {budget} exceeds the training pool")
        _, _, selected = budget_select(X, y, fitness, budget, steps=steps, random_state=seed)
        result[str(multiplier)] = positions[selected].tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("artifacts/ssma/indices.json"))
    args = parser.parse_args()

    config = OmegaConf.load(config_path / "ssma_oracle.yaml")
    if args.datasets:
        config.benchmark.dataset_names = args.datasets
    benchmark = Benchmark(**config.benchmark)
    subsets = {}
    for dataset in benchmark.get_datasets():
        print(f"Searching SSMA for {dataset.name}", flush=True)
        subsets[dataset.name] = search(dataset, args.device)
    if not subsets:
        parser.error("No matching datasets")
    if args.datasets and set(args.datasets) != set(subsets):
        parser.error(f"Missing datasets: {sorted(set(args.datasets) - set(subsets))}")
    reference = Path(__file__).with_name("ssma_oracle_indices.json")
    if args.out.resolve() == reference.resolve():
        parser.error("Choose an output path separate from the published selections")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(subsets, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
