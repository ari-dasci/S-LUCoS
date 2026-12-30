"""Regression tests for the publication protocol, without downloading model weights."""

import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import get_class
from omegaconf import OmegaConf

from lucos.SSMA.search import search
from lucos.unsupervised_context_selection.instance_selection import RandomUnderSampler
from lucos.unsupervised_context_selection.instance_selection_ext import SSMAOracleSampler
from lucos.utils.paths import config_path


def test_paper_configs():
    with initialize_config_dir(version_base=None, config_dir=str(config_path)):
        configs = sorted(config_path.glob("*.yaml"))
        assert len(configs) == 10
        for path in configs:
            cfg = compose(config_name=path.stem)
            for line in OmegaConf.to_yaml(cfg, resolve=True).splitlines():
                if "target: lucos." in line:
                    get_class(line.split("target: ")[1])


def test_balanced_selection():
    labels = np.repeat(np.arange(3), [1, 8, 11])
    selected = (
        RandomUnderSampler(mode="Balanced", use_cache=False)
        .select_instances(np.arange(40).reshape(20, 2), labels, n_samples=9, random_state=4)
        .selected_indices
    )
    assert len(set(selected)) == 9
    assert sorted(np.bincount(labels[selected])) == [1, 4, 4]


def test_published_ssma_subsets():
    indices = json.loads(
        (Path(__file__).parents[1] / "src/lucos/SSMA/ssma_oracle_indices.json").read_text()
    )
    assert len(indices) == 38
    for name, budgets in indices.items():
        C = len(budgets["1"])
        ds = SimpleNamespace(name=name, dataset_split_name=f"{name}_rep0_fold0", num_classes=C)
        sampler = SSMAOracleSampler(dataset=ds)
        rows = max(max(v) for v in budgets.values()) + 1
        X = np.zeros((rows, 2))
        for multiplier in (1, 2, 4):
            got = sampler.select_instances(X, n_samples=C * multiplier).selected_indices
            assert sorted(got) == sorted(budgets[str(multiplier)])
            assert len(set(got)) == C * multiplier
        ds.dataset_split_name = f"{name}_rep1_fold0"
        with pytest.raises(ValueError):
            sampler.select_instances(X, n_samples=C)


def test_ssma_search_uses_train_pool_positions():
    from sklearn.model_selection import train_test_split

    y = pd.Series(np.tile([0, 1, 2], 30))
    X = pd.DataFrame({"n": np.arange(len(y)), "cat": pd.Categorical(y.astype(str))})
    ds = SimpleNamespace(
        X=X, num_classes=3, cat_cols=["cat"], bin_cols=[], categorical_features_indices=(1,), name="tiny"
    )
    ds.get_data_of_split = lambda fold, repeat: (X, y, None, None)
    pool, _ = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)

    class Fitness:
        def __init__(self, x_val, y_val, device, categorical):
            assert categorical == [1]
            assert len(y_val) == 18

        def score(self, X, y):
            return float(X[:, 0].mean())

    selected = search(ds, "cpu", steps=4, evaluator=Fitness)
    assert selected == search(ds, "cpu", steps=4, evaluator=Fitness)
    for multiplier in (1, 2, 4):
        rows = selected[str(multiplier)]
        assert len(set(rows)) == 3 * multiplier
        assert set(rows).issubset(pool)
        assert set(y.iloc[rows]) == {0, 1, 2}


def test_offline_split(tmp_path, monkeypatch):
    """Run the actual preprocessing, split and sampling pipeline on two repeats."""
    from lucos.unsupervised_context_selection import instance_selection as methods
    from lucos.unsupervised_context_selection.experiment_utils import (
        iter_encoded_spaces,
        iter_selection_runs,
        prepare_dataset_split,
    )

    monkeypatch.setattr(methods, "ckpt_folder", tmp_path)
    config = OmegaConf.load(config_path / "balanced_oracle.yaml")
    ds = SimpleNamespace(
        num_classes=3,
        categorical_features_indices=(1,),
        name="tiny",
        suitename=config.benchmark.suitename,
        num_cols=["n"],
        categorical_cols=["cat"],
    )
    X = pd.DataFrame({"n": np.arange(60), "cat": np.tile(["a", "b"], 30)})
    y = pd.Series(np.tile([0, 1, 2], 20))

    def split(fold, repeat):
        ds.dataset_split_name = f"tiny_rep{repeat}_fold{fold}"
        return X.iloc[repeat : repeat + 48], y.iloc[repeat : repeat + 48], X.iloc[-9:], y.iloc[-9:]

    ds.get_data_of_split = split
    seen = []
    for repeat in (0, 1):
        split_data = prepare_dataset_split(ds, repeat, 0, config.experiment)
        (encoded,) = iter_encoded_spaces(config.instance_selection, device="cpu", split=split_data)
        selections = list(iter_selection_runs(encoded, split=split_data))
        assert len(selections) == 15
        for run in selections:
            rows = run.selected_indices
            assert len(np.unique(rows)) == run.n_selected_samples_target
            assert len(set(np.bincount(split_data.y_train.iloc[rows]))) == 1
        seen.append(selections[0].sampler.checkpoint_file)
    assert seen[0] != seen[1]


def test_local_suite_matches_the_archived_datasets(monkeypatch):
    from lucos.utils import dataset

    def unexpected_download(*args):
        pytest.fail("The local suite should be sufficient for filtering and sorting")

    monkeypatch.setattr(dataset, "_import_openml", unexpected_download)
    config = OmegaConf.load(config_path / "sample.yaml")
    suite = dataset.Benchmark(**config.benchmark)
    archived = json.loads(
        (Path(__file__).parents[1] / "src/lucos/SSMA/ssma_oracle_indices.json").read_text()
    )
    assert len(suite.datasets_info_filtered) == 38
    assert set(suite.datasets_info_filtered.dataset_name) == set(archived)


def test_replay_rejects_unknown_budgets_and_invalid_rows(tmp_path):
    name = "tiny"
    ds = SimpleNamespace(name=name, dataset_split_name="tiny_rep0_fold0", num_classes=2)
    positions = tmp_path / "indices.json"
    positions.write_text(json.dumps({name: {"1": [-1, 0], "2": [0, 0, 2, 3]}}))
    sampler = SSMAOracleSampler(dataset=ds, indices_file=positions)
    for count in (2, 4, 8):
        with pytest.raises(ValueError):
            sampler.select_instances(np.zeros((8, 2)), n_samples=count)


def test_published_ssma_search_uses_v25_and_validation_auc(monkeypatch):
    from lucos.SSMA.search import TabPFNEvaluator
    import sys

    class Model:
        @staticmethod
        def create_default_for_version(version, **kwargs):
            assert version == "2.5"
            assert kwargs["n_estimators"] == 2
            assert kwargs["categorical_features_indices"] == [1]
            return Model()

        def fit(self, X, y):
            self.classes_ = np.unique(y)

        def predict_proba(self, X):
            return np.column_stack((1 - X[:, 0], X[:, 0]))

    monkeypatch.setitem(sys.modules, "tabpfn", SimpleNamespace(TabPFNClassifier=Model))
    monkeypatch.setitem(
        sys.modules, "tabpfn.constants", SimpleNamespace(ModelVersion=SimpleNamespace(V2_5="2.5"))
    )
    X = np.array([[0.1, 1], [0.2, 0], [0.6, 1], [0.9, 0]])
    y = np.array([0, 0, 1, 1])
    fitness = TabPFNEvaluator(X, y, "cpu", [1])
    assert fitness.score(X[[0, 2]], y[[0, 2]]) == 1


def test_stage_reports_unavailable_models():
    from lucos.unsupervised_context_selection.run import Experiment

    exp = Experiment.__new__(Experiment)
    exp.failed_evaluators = {"missing"}
    exp.completed_evaluators = {"other"}
    with pytest.raises(RuntimeError, match="missing"):
        exp.check_evaluator_coverage()
    exp.completed_evaluators.add("missing")
    exp.check_evaluator_coverage()
