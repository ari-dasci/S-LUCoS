import hashlib
import logging
import re
from dataclasses import dataclass, replace
from typing import Any, Iterator

import numpy as np
from omegaconf import ListConfig

from lucos.utils.config_utils import get_obj_from_str


logger = logging.getLogger("lucos")


def dataset_result_file_id(dataset_name: str, max_slug_length: int = 80) -> str:
    """Return a readable, collision-resistant identifier safe for filenames."""

    dataset_name = str(dataset_name)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", dataset_name).strip("._-")
    slug = (slug or "dataset")[:max_slug_length].rstrip("._-")
    digest = hashlib.sha256(dataset_name.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{digest}"


def exp_id_with_dataset_split(exp_id: str, split: "DatasetSplit") -> str:
    dataset_id = dataset_result_file_id(split.dataset.name)
    return f"{str(exp_id)}_dataset-{dataset_id}_rep{int(split.repeat)}_fold{int(split.fold)}"


def default_exp_id_for_suitename(suitename: str) -> str:
    suitename_normalized = str(suitename).strip().lower()
    if "tabarena" in suitename_normalized:
        return "tabarena"
    if "openml" in suitename_normalized:
        return "openml"
    sanitized = "".join(
        character if character.isalnum() else "_" for character in suitename_normalized
    ).strip("_")
    return sanitized or "experiment"


@dataclass(frozen=True)
class DatasetSplit:
    dataset: Any
    repeat: int
    fold: int
    x_train: Any
    y_train: Any
    x_test: Any
    y_test: Any
    n_train: int
    dataset_split_name: str
    sizes_to_sample: list[int]
    base_seed: int
    categorical_features_indices: tuple[int, ...]

    def with_evaluation_features(
        self,
        x_train,
        x_test,
        *,
        categorical_features_indices: tuple[int, ...] = (),
    ) -> "DatasetSplit":
        """Return this split with another feature representation for evaluation."""
        return replace(
            self,
            x_train=x_train,
            x_test=x_test,
            n_train=len(x_train),
            categorical_features_indices=tuple(categorical_features_indices),
        )


@dataclass(frozen=True)
class EvaluationContext:
    split: DatasetSplit
    instance_selection_space: str
    instance_selection_algorithm: str
    n_selected_samples: int
    random_state: int | None

    @property
    def dataset_name(self) -> str:
        return str(self.split.dataset.name)

    @property
    def suitename(self) -> str:
        return str(self.split.dataset.suitename)

    @property
    def dataset_split_name(self) -> str:
        return str(self.split.dataset_split_name)

    @property
    def repeat(self) -> int:
        return int(self.split.repeat)

    @property
    def fold(self) -> int:
        return int(self.split.fold)


@dataclass(frozen=True)
class EncodedSpace:
    config: Any
    encoder: Any
    x_train: Any
    x_test: Any = None

    @property
    def name(self) -> str:
        return self.encoder.space_name


@dataclass(frozen=True)
class SelectionRun:
    method_config: Any
    sampler: Any
    sampler_name: str
    n_selected_samples_target: int
    random_state: int | None
    selected_indices: np.ndarray
    selection_time: float | None
    loaded_from_cache: bool


def build_sizes_to_sample(n_train, n_classes, percentages, nclass_multipliers) -> list[int]:
    sizes = [int(round((float(percentage) / 100.0) * n_train)) for percentage in percentages]
    sizes.extend(int(n_classes * int(multiplier)) for multiplier in nclass_multipliers)

    normalized_sizes = []
    for size in sizes:
        size = max(1, min(int(size), int(n_train)))
        if size not in normalized_sizes:
            normalized_sizes.append(size)
    return sorted(normalized_sizes, reverse=True)


def prepare_dataset_split(dataset, repeat, fold, experiment_config) -> DatasetSplit:
    x_train, y_train, x_test, y_test = dataset.get_data_of_split(
        fold=fold,
        repeat=repeat,
    )
    n_train = len(x_train)
    sizes_to_sample = build_sizes_to_sample(
        n_train=n_train,
        n_classes=dataset.num_classes,
        percentages=experiment_config.subsampler_train_percentages,
        nclass_multipliers=experiment_config.subsampler_nclasses_multipliers,
    )
    dataset_split_name = dataset.dataset_split_name
    logger.debug(
        "n_train=%s, n_classes=%s, sample_sizes=%s",
        n_train,
        dataset.num_classes,
        sizes_to_sample,
    )
    return DatasetSplit(
        dataset=dataset,
        repeat=int(repeat),
        fold=int(fold),
        x_train=x_train,
        y_train=y_train,
        x_test=x_test,
        y_test=y_test,
        n_train=n_train,
        dataset_split_name=dataset_split_name,
        sizes_to_sample=sizes_to_sample,
        base_seed=int(experiment_config.get("base_seed", 42)),
        categorical_features_indices=tuple(dataset.categorical_features_indices),
    )


def get_encoder_config(space_config):
    if "instance_selection_space" in space_config:
        return space_config.instance_selection_space
    if "space" in space_config:
        return space_config.space
    raise ValueError("A space config must define 'instance_selection_space' or 'space'.")


def normalize_method_configs(methods_config) -> list:
    if isinstance(methods_config, (list, tuple, ListConfig)):
        return list(methods_config)
    return [methods_config]


def instantiate_encoder(
    encoder_config,
    device,
    dataset=None,
    preprocessor_config=None,
):
    params = dict(encoder_config.get("params", {}) or {})
    params.setdefault("device", device)
    params["dataset"] = dataset
    if preprocessor_config is not None:
        preprocessor_params = dict(preprocessor_config.get("params", {}) or {})
        preprocessor_params["dataset"] = dataset
        params["preprocessor"] = get_obj_from_str(preprocessor_config.target)(**preprocessor_params)
    return get_obj_from_str(encoder_config.target)(**params)


def instantiate_sampler(method_config, space_name, dataset=None):
    params = dict(method_config.get("params", {}) or {})
    params.pop("n_runs", None)
    params["dataset"] = dataset
    params["space_name"] = space_name
    return get_obj_from_str(method_config.target)(**params)


def instantiate_evaluators(
    evaluator_configs,
    device,
    *,
    split: DatasetSplit | None = None,
) -> list:
    evaluators = []
    for evaluator_config in evaluator_configs:
        params = dict(evaluator_config.get("params", {}) or {})
        params.setdefault("device", device)
        params["split"] = split
        evaluators.append(get_obj_from_str(evaluator_config.target)(**params))
    return evaluators


def get_method_runs_and_base_seed(
    method_config,
    default_base_seed: int = 42,
) -> tuple[int, int]:
    n_runs = max(1, int(method_config.get("n_runs", 1)))
    base_seed = int(method_config.get("base_seed", default_base_seed))
    return n_runs, base_seed


def is_all_sampler(sampler) -> bool:
    return sampler.__class__.__name__ == "AllSampler"


def sizes_and_random_states_for_sampler(
    sampler,
    method_config,
    sizes_to_sample,
    n_train,
    default_base_seed: int = 42,
) -> tuple[list[int], list[int | None]]:
    if is_all_sampler(sampler):
        return [int(n_train)], [None]

    n_runs, base_seed = get_method_runs_and_base_seed(method_config, default_base_seed)
    return list(sizes_to_sample), [base_seed + run_idx for run_idx in range(n_runs)]


def encode_train_space(encoder, x_train):
    if not hasattr(encoder, "fit_transform"):
        logger.warning("Encoder %s does not implement fit_transform. Skipping.", encoder.name)
        return None

    try:
        x_train_encoded = encoder.fit_transform(x_train)
    except Exception:
        logger.exception("Encoder %s failed during fit_transform. Skipping.", encoder.name)
        return None

    if x_train_encoded is None or len(x_train_encoded) != len(x_train):
        logger.warning(
            "Encoder %s returned an invalid train length: %s/%s.",
            encoder.name,
            len(x_train_encoded) if x_train_encoded is not None else None,
            len(x_train),
        )
        return None
    return x_train_encoded


def encode_train_test_space(encoder, x_train, x_test):
    try:
        if hasattr(encoder, "fit_transform") and hasattr(encoder, "transform"):
            x_train_space = encoder.fit_transform(x_train)
            x_test_space = encoder.transform(x_test)
        elif hasattr(encoder, "fit_transform_with_test"):
            logger.warning(
                "Encoder %s has no separate transform method; using fit_transform_with_test.",
                encoder.name,
            )
            x_train_space, x_test_space = encoder.fit_transform_with_test(x_train, x_test)
        else:
            logger.warning("Encoder %s has no compatible encoding methods. Skipping.", encoder.name)
            return None, None
    except Exception:
        logger.exception("Encoder %s failed while encoding train and test. Skipping.", encoder.name)
        return None, None

    if x_train_space is None or x_test_space is None:
        return None, None
    if len(x_train_space) != len(x_train) or len(x_test_space) != len(x_test):
        logger.warning(
            "Encoder %s returned invalid lengths. train=%s/%s, test=%s/%s",
            encoder.name,
            len(x_train_space),
            len(x_train),
            len(x_test_space),
            len(x_test),
        )
        return None, None
    return x_train_space, x_test_space


def iter_encoded_spaces(
    spaces_config,
    *,
    device,
    split: DatasetSplit,
    include_test=False,
) -> Iterator[EncodedSpace]:
    for space_index, space_config in enumerate(spaces_config, start=1):
        encoder = instantiate_encoder(
            get_encoder_config(space_config),
            device=device,
            dataset=split.dataset,
            preprocessor_config=space_config.get("instance_selection_preprocessor"),
        )
        logger.info(
            "Space [%s/%s]: %s",
            space_index,
            len(spaces_config),
            encoder.space_name,
        )
        if include_test:
            x_train_space, x_test_space = encode_train_test_space(
                encoder,
                split.x_train,
                split.x_test,
            )
        else:
            x_train_space = encode_train_space(encoder, split.x_train)
            x_test_space = None

        if x_train_space is None:
            continue
        yield EncodedSpace(space_config, encoder, x_train_space, x_test_space)


def iter_selection_runs(
    encoded_space: EncodedSpace,
    *,
    split: DatasetSplit,
) -> Iterator[SelectionRun]:
    method_configs = normalize_method_configs(encoded_space.config.undersampling_methods)
    for method_index, method_config in enumerate(method_configs, start=1):
        sampler = instantiate_sampler(method_config, encoded_space.name, dataset=split.dataset)
        sampler_name = getattr(sampler, "name", method_config.target.split(".")[-1])
        sizes, random_states = sizes_and_random_states_for_sampler(
            sampler,
            method_config,
            split.sizes_to_sample,
            split.n_train,
            split.base_seed,
        )
        logger.info(
            "Method [%s/%s] in %s: %s",
            method_index,
            len(method_configs),
            encoded_space.name,
            sampler_name,
        )
        for n_selected_samples_target in sizes:
            for random_state in random_states:
                selection_result = sampler.select_instances(
                    encoded_space.x_train,
                    np.asarray(split.y_train),
                    n_samples=n_selected_samples_target,
                    random_state=random_state,
                )
                yield SelectionRun(
                    method_config=method_config,
                    sampler=sampler,
                    sampler_name=sampler_name,
                    n_selected_samples_target=int(n_selected_samples_target),
                    random_state=random_state,
                    selected_indices=np.asarray(
                        selection_result.selected_indices,
                        dtype=int,
                    ),
                    selection_time=selection_result.selection_time,
                    loaded_from_cache=selection_result.loaded_from_cache,
                )
