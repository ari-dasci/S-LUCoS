import os
from lucos.utils.paths import datasets_folder, project_folder

import logging
import numpy as np
import pandas as pd
from lucos.utils.evaluation import imbalance_ratio

logger = logging.getLogger("lucos")


def _import_openml():
    os.environ.setdefault("OPENML_CACHE_DIR", str(project_folder / "datasets" / "openml"))
    import openml

    openml.config.set_root_cache_directory(os.environ["OPENML_CACHE_DIR"])
    return openml


def _save_datasets_info_excel(path, datasets_info: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets_info.to_excel(path, index=False)


DATASET_DISTRIBUTION_COLUMNS = [
    "kurtosis",
    "skewness",
    "tail_ratio",
    "MeanTailRat99_01",
]

SUITE_INFO_COLUMNS = [
    "task_id",
    "dataset_id",
    "dataset_name",
    "task_type",
    "n_samples",
    "n_features",
    "size",
    "dist_matrix_size",
    "cols_num",
    "cols_cat",
    "cols_bin",
    "prop_cat",
    "n_classes",
    "imbalance_ratio",
    "nan_ratio",
    *DATASET_DISTRIBUTION_COLUMNS,
    "split_repeats",
    "split_folds",
    "split_samples",
]


def _safe_nanmean(values) -> float:
    values = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan)
    if values.dropna().empty:
        return np.nan
    return float(values.mean(skipna=True))


def _dataset_distribution_stats(X: pd.DataFrame, num_cols) -> dict[str, float]:
    numeric = X[list(num_cols)].apply(pd.to_numeric, errors="coerce") if len(num_cols) else pd.DataFrame()
    if numeric.empty:
        return {column: np.nan for column in DATASET_DISTRIBUTION_COLUMNS}

    # pandas considers bool columns numeric, but NumPy cannot interpolate their
    # quantiles because boolean subtraction is undefined. Treat 0/1 values as
    # floats for these descriptive statistics.
    bool_cols = numeric.select_dtypes(include=["bool"]).columns
    if len(bool_cols):
        numeric[bool_cols] = numeric[bool_cols].astype("float64")

    quantiles = numeric.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99], numeric_only=True)
    iqr = (quantiles.loc[0.75] - quantiles.loc[0.25]).replace(0, np.nan)
    tail_ratio = (quantiles.loc[0.95] - quantiles.loc[0.05]) / iqr
    mean_tail_rat_99_01 = (quantiles.loc[0.99] - quantiles.loc[0.01]) / iqr

    return {
        "kurtosis": _safe_nanmean(numeric.kurtosis().abs()),
        "skewness": _safe_nanmean(numeric.skew().abs()),
        "tail_ratio": _safe_nanmean(tail_ratio),
        "MeanTailRat99_01": _safe_nanmean(mean_tail_rat_99_01),
    }


def _dist_matrix_size_GB(n_train) -> float:
    n_train = int(n_train)
    return (n_train * n_train * np.dtype(np.float32).itemsize) / (2**30)  # size in GB


def Benchmark(suitename, **kwargs):
    return OpenMLBenchmark(suitename, **kwargs)


class BaseBenchmark:
    def _set_filter_attrs(
        self,
        *,
        only_classification=True,
        min_samples=None,
        max_samples=None,
        min_features=None,
        max_features=None,
        min_size=None,
        max_size=None,
        max_classes=None,
        min_ir=None,
        max_ir=None,
        dataset_names=None,
        lite=False,
        sort_by="size",
        ascending=True,
        verbose=True,
    ):
        self.only_classification = only_classification
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.min_features = min_features
        self.max_features = max_features
        self.min_size = min_size
        self.max_size = max_size
        self.max_classes = max_classes
        self.min_ir = min_ir
        self.max_ir = max_ir
        if dataset_names is None:
            self.dataset_names = None
        elif isinstance(dataset_names, str):
            self.dataset_names = [dataset_names]
        else:
            self.dataset_names = [str(dataset_name) for dataset_name in dataset_names]
        self.lite = lite
        if sort_by is None:
            sort_by = "size"
        self.sort_by = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        self.verbose = verbose
        self.ascending = ascending

    def filter_datasets_info(self):
        """
        Get datasets from the metadata table with the specified conditions.
        """
        self.datasets_info_filtered = self.datasets_info.copy()
        num_total_datasets = len(self.datasets_info_filtered)

        if self.only_classification:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["task_type"] == "classification"
            ]
        if self.min_samples is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["n_samples"] >= self.min_samples
            ]
        if self.max_samples is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["n_samples"] < self.max_samples
            ]
        if self.min_features is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["n_features"] >= self.min_features
            ]
        if self.max_features is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["n_features"] <= self.max_features
            ]
        if self.min_size is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["size"] >= self.min_size
            ]
        if self.max_size is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["size"] <= self.max_size
            ]
        if self.max_classes is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["n_classes"] <= self.max_classes
            ]
        if self.min_ir is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["imbalance_ratio"] >= self.min_ir
            ]
        if self.max_ir is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["imbalance_ratio"] <= self.max_ir
            ]
        if self.dataset_names is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered["dataset_name"].astype(str).isin(self.dataset_names)
            ]
            if self.datasets_info_filtered.empty:
                logger.warning(
                    "Dataset name filtering left benchmark '%s' with 0 datasets.",
                    self.suitename,
                )

        missing_sort_columns = [
            column for column in self.sort_by if column not in self.datasets_info_filtered.columns
        ]
        if missing_sort_columns:
            raise ValueError(
                f"Cannot sort benchmark datasets by missing column(s): {missing_sort_columns}. "
                f"Available columns: {list(self.datasets_info_filtered.columns)}"
            )

        self.datasets_info_filtered = self.datasets_info_filtered.sort_values(
            by=self.sort_by,
            ascending=self.ascending,
        ).reset_index(drop=True)
        self.num_of_filtered_datasets = len(self.datasets_info_filtered)

        if self.verbose:
            logger.info(f"Number of datasets: {len(self.datasets_info_filtered)}/{num_total_datasets}")
            logger.info("DATASETS: %s", self.datasets_info_filtered["dataset_name"].values)


class OpenMLBenchmark(BaseBenchmark):
    """
    TabArena classification tasks and repeat-aware training folds.
    """

    def __init__(
        self,
        suitename,
        only_classification=True,
        min_samples=None,
        max_samples=None,
        min_features=None,
        max_features=None,
        min_size=None,
        max_size=None,
        max_classes=None,
        min_ir=None,
        max_ir=None,
        dataset_names=None,
        lite=False,
        sort_by="size",
        ascending=True,
        verbose=True,
        **kwargs,
    ):
        self.suitename = suitename
        # but the number of instances would no longer be chosen based on the number of classes.
        self._set_filter_attrs(
            only_classification=only_classification,
            min_samples=min_samples,
            max_samples=max_samples,
            min_features=min_features,
            max_features=max_features,
            min_size=min_size,
            max_size=max_size,
            max_classes=max_classes,
            min_ir=min_ir,
            max_ir=max_ir,
            dataset_names=dataset_names,
            lite=lite,
            sort_by=sort_by,
            ascending=ascending,
            verbose=verbose,
        )
        self.excel_path = datasets_folder / f"{self.suitename}.xlsx"
        self.suite = None
        self.tasks = []

        self.n_folds = 3 if suitename == "tabarena-v0.1" else None

        suite_info_found = self.load_suite_info()
        if suite_info_found:
            self.tasks = self.datasets_info["task_id"].dropna().astype(int).tolist()
            if self.verbose:
                logger.info(
                    f"Loaded suite info from {self.excel_path}. Skipping OpenML suite metadata request."
                )
        else:
            # only once
            if self.verbose:
                logger.info(
                    f"Suite info not found in {self.excel_path}. Downloading suite and saving info in excel file."
                )
            self._load_suite_from_openml()
            self.download_suite()

        self.filter_datasets_info()

    def _load_suite_from_openml(self):
        openml = _import_openml()
        try:
            self.suite = openml.study.get_suite(self.suitename)
            self.tasks = self.suite.tasks
        except Exception as exc:
            logger.warning(
                "Could not load OpenML suite metadata for %s. If %s exists, it will be used to run offline; "
                "otherwise the benchmark cannot be initialized. Original error: %s",
                self.suitename,
                self.excel_path,
                exc,
            )
            raise

    def download_suite(self):
        # Download the suite of datasets in the OpenML cache folder and save the datasets info in an excel file.

        rows = []
        if self.verbose:
            logger.info(f"Downloading suite {self.suitename} and saving info in excel file.")
        for task_id in self.tasks:
            dataset = Dataset(self.suitename, task_id, self.lite)

            rows.append(
                [
                    task_id,
                    dataset.id,
                    dataset.name,
                    dataset.task_type,
                    dataset.X.shape[0],
                    dataset.X.shape[1],
                    dataset.X.shape[0] * dataset.X.shape[1],
                    dataset.dist_matrix_size,
                    len(dataset.num_cols),
                    len(dataset.cat_cols),
                    len(dataset.bin_cols),
                    dataset.prop_cat,
                    dataset.num_classes,
                    dataset.imbalance_ratio,
                    dataset.nan_ratio,
                    dataset.kurtosis,
                    dataset.skewness,
                    dataset.tail_ratio,
                    dataset.MeanTailRat99_01,
                    dataset.n_repeats,
                    dataset.full_folds,
                    dataset.split_samples,
                ]
            )

        self.datasets_info = pd.DataFrame(rows, columns=SUITE_INFO_COLUMNS)

        _save_datasets_info_excel(self.excel_path, self.datasets_info)
        if self.verbose:
            logger.info(f"Suite {self.suitename} downloaded and info saved in {self.excel_path}.")

    def load_suite_info(self):
        try:
            self.datasets_info = pd.read_excel(self.excel_path)
            # The shipped TabArena sheet predates the optional distribution
            # statistics. Its task IDs and split definitions are authoritative.
            if "size" not in self.datasets_info and {"n_samples", "n_features"} <= set(self.datasets_info):
                self.datasets_info["size"] = self.datasets_info.n_samples * self.datasets_info.n_features
            required = {
                "task_id",
                "dataset_name",
                "task_type",
                "n_classes",
                "n_samples",
                "n_features",
                "imbalance_ratio",
                *self.sort_by,
            }
            missing_columns = sorted(required.difference(self.datasets_info))
            if missing_columns:
                logger.warning(
                    "Suite info in %s is missing expected column(s) %s. "
                    "Downloading the benchmark again to regenerate the Excel file.",
                    self.excel_path,
                    missing_columns,
                )
                return False
            return True
        except FileNotFoundError:
            return False

    def get_datasets(self):
        for task_id in self.datasets_info_filtered["task_id"].values:
            dataset = Dataset(self.suitename, int(task_id), self.lite)
            yield dataset


class Dataset:
    def __init__(self, suitename, task_id, lite=False):
        openml = _import_openml()
        self.suitename = suitename
        self.task = openml.tasks.get_task(task_id)
        self.task_type = Dataset._resolve_task_type(self.task)
        self.dataset = openml.datasets.get_dataset(self.task.dataset_id)
        self.id = self.dataset.dataset_id
        self.name = self.dataset.name
        self.fold = None
        self.repeat = None
        self.lite = lite
        self.n_repeats, self.full_folds, self.split_samples = self.task.get_split_dimensions()
        self.n_folds = self.full_folds
        if lite:
            logger.info(
                f"Using lite version of dataset {self.name} with only 1 fold and 1 repeat. Original was {self.n_folds} folds, {self.n_repeats} repeats and {self.split_samples} samples."
            )
            self.n_folds = 1
            self.n_repeats = 1
            self.split_samples = 1

        self.dataset_split_name = f"{self.name}_repX_foldX"

        self.X, self.y, categorical_indicator, attribute_names = self.dataset.get_data(
            dataset_format="dataframe", target=self.dataset.default_target_attribute
        )

        self.x_train_size = int(
            np.ceil(self.X.shape[0] / self.n_folds * (self.n_folds - 1))
        )  # training size for one fold
        self.dist_matrix_size = _dist_matrix_size_GB(self.x_train_size)
        self.nan_ratio = self.X.isnull().mean().mean()

        if self.task_type == "classification":
            self.num_classes = len(self.y.unique())
            self.imbalance_ratio = imbalance_ratio(self.y)
        else:
            self.num_classes = None
            self.imbalance_ratio = None

        all_cols = np.array(attribute_names)
        categorical_indicator = np.array(categorical_indicator)

        cat_cols = [col for col in all_cols[categorical_indicator]]
        num_cols = [col for col in all_cols[~categorical_indicator]]

        # OpenML sometimes flags date/text columns as numeric. Keep only real numeric columns here
        # so later mean-based imputation is applied exclusively to numeric data.
        non_numeric_num_cols = [c for c in num_cols if not pd.api.types.is_numeric_dtype(self.X[c])]
        if non_numeric_num_cols:
            logger.info(
                f"dataset {self.name} has {len(non_numeric_num_cols)} non-numeric columns marked as numeric by OpenML: {non_numeric_num_cols}. Treating them as categorical."
            )
            cat_cols.extend(non_numeric_num_cols)
            num_cols = [c for c in num_cols if c not in non_numeric_num_cols]
            for new_cat_col in non_numeric_num_cols:
                logger.info(
                    f"Casting column {new_cat_col}: num of distinct values: {self.X[new_cat_col].nunique()}"
                )

        bin_cols = [
            c
            for c in cat_cols
            if (self.X[c].dropna().nunique() <= 2)
            and (
                self.X[c]
                .dropna()
                .astype(str)
                .str.lower()
                .isin(["yes", "no", "true", "false", "t", "f", "1", "0"])
            ).all()
        ]
        cat_cols = [c for c in cat_cols if c not in bin_cols]

        # We assume there are no classes in test that are absent from train
        from sklearn.preprocessing import LabelEncoder

        self.y = LabelEncoder().fit_transform(self.y.values)
        self.y = pd.Series(self.y, index=self.X.index)

        self.cat_cols = [str(c) for c in cat_cols]  # np.str_ to str
        self.num_cols = [str(c) for c in num_cols]
        self.bin_cols = [str(c) for c in bin_cols]
        total_features = self.X.shape[1]
        self.prop_cat = (
            min(1.0, max(0.0, (len(self.cat_cols) + len(self.bin_cols)) / total_features))
            if total_features
            else 0.0
        )
        categorical_columns = set(self.cat_cols) | set(self.bin_cols)
        self.categorical_cols = [
            str(column) for column in self.X.columns if str(column) in categorical_columns
        ]
        self.categorical_features_indices = tuple(
            index for index, column in enumerate(self.X.columns) if str(column) in categorical_columns
        )

        distribution_stats = _dataset_distribution_stats(self.X, self.num_cols)
        self.kurtosis = distribution_stats["kurtosis"]
        self.skewness = distribution_stats["skewness"]
        self.tail_ratio = distribution_stats["tail_ratio"]
        self.MeanTailRat99_01 = distribution_stats["MeanTailRat99_01"]

    @staticmethod
    def _resolve_task_type(task):
        """
        return "classification", "regression", or "unknown_{id}" based on the task's type information.
        """
        raw_task_type = getattr(task, "task_type_id", None)
        if raw_task_type is None:
            raw_task_type = getattr(task, "task_type", None)

        task_type_id = -1

        # OpenML can expose task type as an int, a string, or a TaskType enum/object.
        try:
            task_type_id = int(raw_task_type)
        except (TypeError, ValueError):
            for attr in ("value", "id", "task_type_id"):
                attr_value = getattr(raw_task_type, attr, None)
                if attr_value is None:
                    continue
                try:
                    task_type_id = int(attr_value)
                    break
                except (TypeError, ValueError):
                    continue

        if task_type_id == -1 and raw_task_type is not None:
            task_type_name = str(getattr(raw_task_type, "name", raw_task_type)).lower()
            if "classification" in task_type_name:
                task_type_id = 1
            elif "regression" in task_type_name:
                task_type_id = 2

        if task_type_id == 1:
            return "classification"
        if task_type_id == 2:
            return "regression"
        return f"unknown_{task_type_id}"

    def get_data_of_split(
        self, fold, repeat, numpy_arrays=False, subsample_to=None, subsample_random_state=42
    ):
        self.fold = fold
        self.repeat = repeat
        self.dataset_split_name = f"{self.name}_rep{repeat}_fold{fold}"
        train_indices, test_indices = self.task.get_train_test_split_indices(fold=fold, repeat=repeat)
        x_train, y_train = (self.X.iloc[train_indices].copy(), self.y.iloc[train_indices].copy())
        x_test, y_test = (self.X.iloc[test_indices].copy(), self.y.iloc[test_indices].copy())

        # Subsample the training data if specified
        if subsample_to is not None and subsample_to < len(x_train):
            sampled_indices = x_train.sample(n=subsample_to, random_state=subsample_random_state).index
            x_train = x_train.loc[sampled_indices].reset_index(drop=True)
            y_train = y_train.loc[sampled_indices].reset_index(drop=True)
            self.dataset_split_name += f"_subsample{subsample_to}_seed{subsample_random_state}"
            self.name += f"_subsample{subsample_to}_seed{subsample_random_state}"

        if numpy_arrays:
            x_train = x_train.values
            y_train = y_train.values
            x_test = x_test.values
            y_test = y_test.values

        return x_train, y_train, x_test, y_test
