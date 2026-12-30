import os
import tempfile
from pathlib import Path
from lucos.utils.log_utils import init_wandb, setup_logging
import torch
import logging
import warnings
import numpy as np
import pandas as pd
import hydra
from omegaconf import DictConfig, open_dict
from time import perf_counter
from lucos.utils.dataset import Benchmark
from lucos.utils.evaluation import imbalance_ratio, ucd
from lucos.utils.paths import (
    config_path,
    lucos_experiment_data_folder,
)
from lucos.utils.reproducibility import GLOBAL_SEED, seed_everything
from lucos.utils.preprocessing import select_X_y_with_indexes
from lucos.unsupervised_context_selection.experiment_utils import (
    EvaluationContext,
    default_exp_id_for_suitename,
    exp_id_with_dataset_split,
    instantiate_evaluators,
    iter_encoded_spaces,
    iter_selection_runs,
    prepare_dataset_split,
)

logger = logging.getLogger("lucos")
HYDRA_CONFIG_PATH = str(config_path)


pd.options.mode.copy_on_write = True


warnings.filterwarnings(
    "ignore",
    message=r".*torch\.cuda\.reset_max_memory_allocated now calls torch\.cuda\.reset_peak_memory_stats.*",
    category=FutureWarning,
    module=r"torch\.cuda\.memory",
)


class Experiment:
    def __init__(self, config):
        self.config = config
        self.completed_evaluators = set()
        self.failed_evaluators = set()
        self.device = config.experiment.device
        self.exp_id = config.experiment.exp_id
        self.repeats = list(config.benchmark.get("repeats", [0]))
        self.folds = list(config.benchmark.get("folds", [0]))
        self.base_seed = int(config.experiment.get("base_seed", GLOBAL_SEED))
        seed_everything(self.base_seed)
        logger.info("Global deterministic seed set to %s", self.base_seed)
        self.recompute_evaluator = bool(config.experiment.get("recompute_evaluator", False))
        self.save_results_every_appends = max(
            1, int(config.experiment.get("save_results_every_appends", 1))
        )
        self._pending_result_appends = 0
        self._results_dirty = False
        self._pending_selection_appends = 0
        self._selections_dirty = False
        self.experiment_results_folder = lucos_experiment_data_folder(self.exp_id)
        self.evaluations_basename = ""
        self.evaluations_filename = ""
        self.selections_basename = ""
        self.selections_filename = ""

        self.results_columns = [
            "dataset_name",
            "repeat",
            "fold",
            "instance_selection_space",
            "instance_selection_algorithm",
            "n_selected_samples",
            "random_state",
            "evaluator",
            "metric",
            "value",
        ]
        self.result_key_columns = [
            "dataset_name",
            "repeat",
            "fold",
            "instance_selection_space",
            "instance_selection_algorithm",
            "n_selected_samples",
            "random_state",
            "evaluator",
            "metric",
        ]
        self.selection_columns = [
            "dataset_name",
            "repeat",
            "fold",
            "instance_selection_space",
            "instance_selection_algorithm",
            "n_selected_samples",
            "random_state",
            "selection_time",
            "UCD",
            "imbalance_ratio",
        ]
        self.selection_key_columns = [
            "dataset_name",
            "repeat",
            "fold",
            "instance_selection_space",
            "instance_selection_algorithm",
            "n_selected_samples",
            "random_state",
        ]

        self.results = pd.DataFrame(columns=self.results_columns)
        self._existing_result_keys = self._build_existing_result_keys(self.results)
        self.selections = pd.DataFrame(columns=self.selection_columns)
        self.wandb_run = init_wandb(
            config=self.config,
            run_name=self.exp_id,
            default_project="lucos_context_selection",
        )

        logger.info(f"Using device: {self.device}")
        logger.info(f"Repeats to run: {self.repeats}")
        logger.info(f"Folds to run: {self.folds}")
        logger.info(f"Base seed: {self.base_seed}")
        logger.info(f"Saving results every {self.save_results_every_appends} append(s)")

    def _set_results_file_for_exp_id(self, exp_id: str) -> None:
        if getattr(self, "_results_dirty", False) and self.evaluations_filename:
            self._save_pending_results("before switching results file")
        if getattr(self, "_selections_dirty", False) and self.selections_filename:
            self._save_pending_selections("before switching selections file")

        self.current_exp_id = str(exp_id)
        self.evaluations_basename = f"evaluations_{self.current_exp_id}"
        self.evaluations_filename = str(
            self.experiment_results_folder / "raw" / "evaluations" / f"{self.evaluations_basename}.csv"
        )
        self.selections_basename = f"selections_{self.current_exp_id}"
        self.selections_filename = str(
            self.experiment_results_folder / "raw" / "selections" / f"{self.selections_basename}.csv"
        )
        with open_dict(self.config):
            self.config.evaluations_basename = self.evaluations_basename
            self.config.evaluations_filename = self.evaluations_filename
            self.config.selections_basename = self.selections_basename
            self.config.selections_filename = self.selections_filename
        self.results = self._load_existing_results()
        self._existing_result_keys = self._build_existing_result_keys(self.results)
        self.selections = self._load_existing_selections()

    def _set_results_file_for_split(self, split) -> None:
        self._set_results_file_for_exp_id(exp_id_with_dataset_split(self.exp_id, split))

    def _load_existing_results(self):
        if not os.path.exists(self.evaluations_filename):
            return pd.DataFrame(columns=self.results_columns)

        try:
            df = pd.read_csv(self.evaluations_filename)
        except Exception as error:
            raise RuntimeError(
                f"Could not read existing evaluations CSV {self.evaluations_filename}. "
                "Refusing to overwrite it with an empty result set."
            ) from error

        return self._normalize_loaded_results(df)

    def _normalize_loaded_results(self, df: pd.DataFrame) -> pd.DataFrame:
        if {"evaluation_method", "AUC"}.issubset(df.columns) and not {
            "evaluator",
            "metric",
            "value",
        }.issubset(df.columns):
            df = df.rename(columns={"evaluation_method": "evaluator", "AUC": "value"})
            df["metric"] = "AUC"

        optional_missing_fill = {
            "repeat": 0,
            "random_state": np.nan,
        }
        missing = [c for c in self.results_columns if c not in df.columns]
        for optional_col, default_value in optional_missing_fill.items():
            if optional_col in missing:
                df[optional_col] = default_value
                missing.remove(optional_col)

        if missing:
            raise ValueError(
                f"Existing evaluations file {self.evaluations_filename} is missing columns {missing}. "
                "Please remove or rename the file to run this experiment."
            )
        return df[self.results_columns]

    def _load_existing_selections(self):
        if not os.path.exists(self.selections_filename):
            return pd.DataFrame(columns=self.selection_columns)

        try:
            selections = pd.read_csv(self.selections_filename)
        except Exception as error:
            raise RuntimeError(
                f"Could not read existing selections CSV {self.selections_filename}. "
                "Refusing to overwrite it with an empty selection set."
            ) from error

        missing = [column for column in self.selection_columns if column not in selections.columns]
        if missing:
            raise ValueError(
                f"Existing selections file {self.selections_filename} is missing columns {missing}. "
                "Please remove or rename the file to run this experiment."
            )
        return selections[self.selection_columns]

    def _save_dataframe(self, dataframe, filename, description):
        target_path = Path(filename)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        total_start = perf_counter()

        temp_handle = tempfile.NamedTemporaryFile(
            mode="wb",
            suffix=".csv",
            prefix=f".{target_path.stem}_",
            dir=str(target_path.parent),
            delete=False,
        )
        temp_path = Path(temp_handle.name)
        temp_handle.close()

        try:
            step_start = perf_counter()
            dataframe.to_csv(temp_path, index=False)
            to_csv_time = perf_counter() - step_start

            step_start = perf_counter()
            os.replace(temp_path, target_path)
            replace_time = perf_counter() - step_start

            # Set permissions to: Everyone can read and write.
            # If permissions cannot be changed, keep going.
            step_start = perf_counter()

            permissions_time = perf_counter() - step_start

            total_time = perf_counter() - total_start
            logger.debug(
                "Saved %s CSV to %s in %.3fs (to_csv=%.3fs, replace=%.3fs, chmod=%.3fs)",
                description,
                target_path,
                total_time,
                to_csv_time,
                replace_time,
                permissions_time,
            )

        finally:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def _save_results(self):
        self._save_dataframe(self.results, self.evaluations_filename, "evaluation results")

    def _save_selections(self):
        self._save_dataframe(self.selections, self.selections_filename, "selection results")

    def _save_pending_results(self, reason: str) -> None:
        if not self._results_dirty:
            return

        self._save_results()
        self._pending_result_appends = 0
        self._results_dirty = False

    def _save_pending_selections(self, reason: str) -> None:
        if not self._selections_dirty:
            return

        # logger.info("Saving pending selections (%s)", reason)
        self._save_selections()
        self._pending_selection_appends = 0
        self._selections_dirty = False

    def _selection_key_mask(self, selection_result):
        mask = (
            self.selections["dataset_name"].astype(str).eq(str(selection_result["dataset_name"]))
            & pd.to_numeric(self.selections["repeat"], errors="coerce").eq(int(selection_result["repeat"]))
            & pd.to_numeric(self.selections["fold"], errors="coerce").eq(int(selection_result["fold"]))
            & self.selections["instance_selection_space"]
            .astype(str)
            .eq(str(selection_result["instance_selection_space"]))
            & self.selections["instance_selection_algorithm"]
            .astype(str)
            .eq(str(selection_result["instance_selection_algorithm"]))
            & pd.to_numeric(self.selections["n_selected_samples"], errors="coerce").eq(
                int(selection_result["n_selected_samples"])
            )
        )
        random_state = selection_result["random_state"]
        random_state_values = pd.to_numeric(self.selections["random_state"], errors="coerce")
        if random_state is None or pd.isna(random_state):
            return mask & random_state_values.isna()
        return mask & random_state_values.eq(int(random_state))

    def _append_selection_result(self, selection_result):
        selection_result = {
            column: selection_result.get(column, np.nan) for column in self.selection_columns
        }
        existing_mask = self._selection_key_mask(selection_result)
        existing_indices = self.selections.index[existing_mask].tolist()
        changed = False

        if not existing_indices:
            new_row = pd.DataFrame([selection_result], columns=self.selection_columns)
            if self.selections.empty:
                self.selections = new_row
            else:
                # Drop all-NA columns before concatenation to avoid pandas' FutureWarning
                # about the upcoming change in dtype inference for all-NA entries.
                frames = [dataframe.dropna(axis=1, how="all") for dataframe in (self.selections, new_row)]
                self.selections = pd.concat(frames, ignore_index=True).reindex(
                    columns=self.selection_columns
                )
            changed = True
        else:
            row_index = existing_indices[-1]
            for metric_name in ("selection_time", "UCD", "imbalance_ratio"):
                new_value = selection_result[metric_name]
                if pd.isna(new_value):
                    continue
                old_value = self.selections.at[row_index, metric_name]
                if pd.isna(old_value) or old_value != new_value:
                    self.selections.at[row_index, metric_name] = new_value
                    changed = True

        if not changed:
            return

        self._pending_selection_appends += 1
        self._selections_dirty = True
        if self._pending_selection_appends >= self.save_results_every_appends:
            self._save_pending_selections("save interval reached")

    @staticmethod
    def _compute_selection_metrics(y_selected, num_classes):
        # NOTE: If UCD is < 1, imbalance_ratio is not NaN, but it is not a valid value
        return {
            "UCD": ucd(y_selected, num_classes),
            "imbalance_ratio": imbalance_ratio(y_selected),
        }

    def _append_results(self, rows):
        if not rows:
            return

        new_rows = pd.DataFrame(rows).reindex(columns=self.results_columns)

        # Check for NaN values in new_rows
        if new_rows.isna().any().any():
            nan_info = new_rows.isna().sum()
            cols_with_nan = nan_info[nan_info > 0].to_dict()
            rows_with_any_nan = new_rows.isna().any(axis=1).sum()
            # WHEN/HOW CAN THIS HAPPEN??
            # I had this error: The behavior of DataFrame concatenation with empty or all-NA entries is deprecated. In a future version, this will no longer exclude empty or all-NA columns when determining the result dtypes. To retain the old behavior, exclude the relevant entries before the concat operation. self.results = pd.concat([self.results, new_rows], ignore_index=True)
            logger.warning(
                f"Found {rows_with_any_nan} row(s) with NaN values in new results. "
                f"Affected columns: {cols_with_nan}"
            )

        if new_rows.empty:
            logger.warning("No new results to append after filtering duplicates.")
            return

        duplicate_new_key_mask = new_rows.duplicated(subset=self.result_key_columns, keep=False)
        if duplicate_new_key_mask.any():
            n_duplicate_new_rows = int(duplicate_new_key_mask.sum())
            n_duplicate_new_keys = int(
                new_rows.loc[duplicate_new_key_mask, self.result_key_columns].drop_duplicates().shape[0]
            )
            if self.recompute_evaluator:
                logger.warning(
                    "Recompute generated %s row(s) for %s duplicate result key(s). "
                    "Keeping the last computed metric value for each key.",
                    n_duplicate_new_rows,
                    n_duplicate_new_keys,
                )
                new_rows = new_rows.drop_duplicates(
                    subset=self.result_key_columns, keep="last"
                ).reset_index(drop=True)
            else:
                raise ValueError(
                    f"Generated {n_duplicate_new_rows} row(s) for {n_duplicate_new_keys} duplicate result key(s) "
                    "while recompute_evaluator=False."
                )

        if not self.results.empty:
            new_keys = {self._make_result_key_from_row(row) for _, row in new_rows.iterrows()}
            existing_mask = self.results.apply(
                lambda row: self._make_result_key_from_row(row) not in new_keys,
                axis=1,
            )
            removed_rows = int((~existing_mask).sum())
            if removed_rows > 0:
                logger.info(
                    "Updating evaluator results: replacing %s existing row(s) in %s",
                    removed_rows,
                    self.evaluations_filename,
                )
                self.results = self.results.loc[existing_mask].reset_index(drop=True)

        if self.results.empty:
            self.results = new_rows
        else:
            self.results = pd.concat([self.results, new_rows], ignore_index=True)

        self._pending_result_appends += 1
        self._results_dirty = True

        self._log_wandb_rows(new_rows)

        if self._pending_result_appends >= self.save_results_every_appends:
            self._save_pending_results("save interval reached")

    def _log_wandb_rows(self, rows: pd.DataFrame) -> None:
        if self.wandb_run is None or rows.empty:
            return

        try:
            import wandb

            self.wandb_run.log({"context_selection_results": wandb.Table(dataframe=rows)})
            for _, row in rows.iterrows():
                log_data = {
                    "context_selection/value": float(row["value"]),
                    "selection/n_selected_samples": int(row["n_selected_samples"]),
                    "split/repeat": int(row["repeat"]),
                    "split/fold": int(row["fold"]),
                    "dataset_name": str(row["dataset_name"]),
                    "selection/space": str(row["instance_selection_space"]),
                    "selection/algorithm": str(row["instance_selection_algorithm"]),
                    "evaluation/evaluator": str(row["evaluator"]),
                    "evaluation/metric": str(row["metric"]),
                }
                if not pd.isna(row["random_state"]):
                    log_data["selection/random_state"] = int(row["random_state"])
                self.wandb_run.log(log_data)
        except Exception as exc:
            logger.warning("Could not log rows to wandb: %s", exc)

    @staticmethod
    def _make_result_key(context, evaluator, metric):
        return (
            context.dataset_name,
            context.repeat,
            context.fold,
            str(context.instance_selection_space),
            str(context.instance_selection_algorithm),
            int(context.n_selected_samples),
            None if pd.isna(context.random_state) else int(context.random_state),
            str(evaluator),
            str(metric),
        )

    @staticmethod
    def _make_result_key_from_row(row):
        return (
            str(row["dataset_name"]),
            int(row["repeat"]),
            int(row["fold"]),
            str(row["instance_selection_space"]),
            str(row["instance_selection_algorithm"]),
            int(row["n_selected_samples"]),
            None if pd.isna(row["random_state"]) else int(row["random_state"]),
            str(row["evaluator"]),
            str(row["metric"]),
        )

    def _metric_rows_from_evaluation(
        self,
        *,
        context,
        evaluator_name,
        metrics,
    ):
        rows = []
        for metric_name, metric_value in metrics.items():
            result_key = self._make_result_key(
                context=context,
                evaluator=evaluator_name,
                metric=metric_name,
            )
            if pd.isna(metric_value) or not np.isfinite(metric_value):
                # This happens when the evaluator returns None for PredictionTime because the model cached the prediction.
                # Do not write an invalid value: this preserves a previous valid value and leaves a missing metric
                # eligible for a later retry.
                logger.info(
                    f"{context.dataset_name} Repeat {context.repeat} Fold {context.fold}. Skipping invalid metric value "
                    f"| evaluator={evaluator_name} | metric={metric_name} "
                    f"| space={context.instance_selection_space} | method={context.instance_selection_algorithm} "
                    f"| n_selected={context.n_selected_samples} | random_state={context.random_state}"
                )
                continue

            if result_key in self._existing_result_keys:
                logger.info(
                    f"{context.dataset_name} Repeat {context.repeat} Fold {context.fold}. Updating existing metric "
                    f"| evaluator={evaluator_name} | metric={metric_name} | space={context.instance_selection_space} "
                    f"| method={context.instance_selection_algorithm} | n_selected={context.n_selected_samples} | random_state={context.random_state}"
                )

            rows.append(
                {
                    "dataset_name": context.dataset_name,
                    "repeat": context.repeat,
                    "fold": context.fold,
                    "instance_selection_space": context.instance_selection_space,
                    "instance_selection_algorithm": context.instance_selection_algorithm,
                    "n_selected_samples": int(context.n_selected_samples),
                    "random_state": None if context.random_state is None else int(context.random_state),
                    "evaluator": evaluator_name,
                    "metric": metric_name,
                    "value": metric_value,
                }
            )
            self._existing_result_keys.add(result_key)

        return rows

    def _build_existing_result_keys(self, df: pd.DataFrame):
        required = {
            "dataset_name",
            "repeat",
            "fold",
            "instance_selection_space",
            "instance_selection_algorithm",
            "n_selected_samples",
            "random_state",
            "evaluator",
            "metric",
        }
        if df is None or df.empty or any(col not in df.columns for col in required):
            return set()

        keys = set()
        for _, row in df.iterrows():
            try:
                key = self._make_result_key_from_row(row)
            except Exception:
                continue
            keys.add(key)
        return keys

    def _has_all_evaluator_metrics(
        self,
        *,
        context,
        evaluator,
    ):

        if self.recompute_evaluator:
            return False

        return all(
            self._make_result_key(
                context=context,
                evaluator=evaluator.name,
                metric=metric_name,
            )
            in self._existing_result_keys
            for metric_name in evaluator.metrics
        )

    def _get_existing_evaluator_metrics(
        self,
        *,
        context,
        evaluator_name,
    ):
        if self.results is None or self.results.empty:
            return {}

        random_state_norm = (
            None
            if context.random_state is None or pd.isna(context.random_state)
            else int(context.random_state)
        )
        mask = (
            (self.results["dataset_name"].astype(str) == context.dataset_name)
            & (self.results["repeat"].astype(int) == context.repeat)
            & (self.results["fold"].astype(int) == context.fold)
            & (
                self.results["instance_selection_space"].astype(str)
                == str(context.instance_selection_space)
            )
            & (
                self.results["instance_selection_algorithm"].astype(str)
                == str(context.instance_selection_algorithm)
            )
            & (self.results["n_selected_samples"].astype(int) == int(context.n_selected_samples))
            & (self.results["evaluator"].astype(str) == str(evaluator_name))
        )
        random_state_values = pd.to_numeric(self.results["random_state"], errors="coerce")
        if random_state_norm is None:
            mask &= random_state_values.isna()
        else:
            mask &= random_state_values.eq(random_state_norm)

        return {str(row["metric"]): row["value"] for _, row in self.results.loc[mask].iterrows()}

    def _get_or_evaluate_metrics(
        self,
        *,
        evaluator,
        x_train,
        y_train,
        context,
    ):
        evaluator_name = evaluator.name
        has_all_evaluator_metrics = self._has_all_evaluator_metrics(
            context=context,
            evaluator=evaluator,
        )

        if has_all_evaluator_metrics:
            metrics = self._get_existing_evaluator_metrics(
                context=context,
                evaluator_name=evaluator_name,
            )
            logger.info(
                f"Skipping already computed evaluator | evaluator={evaluator_name:<10} "
                f"| space={context.instance_selection_space} "
                f"| method={context.instance_selection_algorithm} | n_selected={context.n_selected_samples} "
                f"| random_state={context.random_state} | metrics={evaluator.metrics}"
            )
            self.completed_evaluators.add(evaluator_name)
            return metrics, False

        logger.info(
            f"Evaluating: evaluator={evaluator_name} "
            f"| space={context.instance_selection_space} | method={context.instance_selection_algorithm} "
            f"| n_selected={context.n_selected_samples} | random_state={context.random_state}"
        )
        try:
            metrics = evaluator.eval(
                x_train,
                y_train,
                context.split.x_test,
                context.split.y_test,
                context=context,
            )
        except Exception as e:
            logger.exception(
                f"Evaluating: evaluator={evaluator_name} failed "
                f"| space={context.instance_selection_space} | method={context.instance_selection_algorithm} "
                f"| n_selected={context.n_selected_samples} | random_state={context.random_state} | error={e}"
            )
            self.failed_evaluators.add(evaluator_name)
            return None, False

        if metrics is None:
            logger.warning(
                f"Evaluating: evaluator={evaluator_name} returned None "
                f"| space={context.instance_selection_space} | method={context.instance_selection_algorithm} "
                f"| n_selected={context.n_selected_samples} | random_state={context.random_state}"
            )
            self.failed_evaluators.add(evaluator_name)
            return None, False

        self.completed_evaluators.add(evaluator_name)
        return metrics, True

    def _resolve_evaluators(self, split):
        return instantiate_evaluators(
            self.config.evaluation,
            device=self.device,
            split=split,
        )

    def eval_dataset_split(self, split):
        logger.debug("Starting split evaluation")

        evaluators = self._resolve_evaluators(split)

        encoded_spaces = iter_encoded_spaces(
            self.config.instance_selection,
            device=self.device,
            split=split,
        )
        for encoded_space in encoded_spaces:
            for selection in iter_selection_runs(encoded_space, split=split):
                x_train_sel, y_train_sel = select_X_y_with_indexes(
                    split.x_train,
                    split.y_train,
                    selection.selected_indices,
                )
                selection_metrics = self._compute_selection_metrics(
                    y_train_sel,
                    split.dataset.num_classes,
                )
                self._append_selection_result(
                    {
                        "dataset_name": split.dataset.name,
                        "repeat": split.repeat,
                        "fold": split.fold,
                        "instance_selection_space": encoded_space.name,
                        "instance_selection_algorithm": selection.sampler_name,
                        "n_selected_samples": selection.n_selected_samples_target,
                        "random_state": selection.random_state,
                        "selection_time": selection.selection_time,
                        **selection_metrics,
                    }
                )
                context = EvaluationContext(
                    split=split,
                    instance_selection_space=encoded_space.name,
                    instance_selection_algorithm=selection.sampler_name,
                    n_selected_samples=selection.n_selected_samples_target,
                    random_state=selection.random_state,
                )
                rows = []
                for evaluator in evaluators:
                    metrics, was_computed = self._get_or_evaluate_metrics(
                        evaluator=evaluator,
                        x_train=x_train_sel,
                        y_train=y_train_sel,
                        context=context,
                    )
                    if metrics is None or not was_computed:
                        continue
                    rows.extend(
                        self._metric_rows_from_evaluation(
                            context=context,
                            evaluator_name=evaluator.name,
                            metrics=metrics,
                        )
                    )
                if rows:
                    self._append_results(rows)

        logger.debug("Finished split evaluation")
        self._save_pending_results("finished split")
        self._save_pending_selections("finished split")

        return None

    def eval_dataset(self, dataset, i, n):
        """
        Parameters:
            dataset: Dataset object to evaluate. It must expose ``name`` and ``n_folds``.
            i: Zero-based index of the dataset in the benchmark iteration.
            n: Total number of filtered benchmark datasets.
        """
        available_folds = set(range(dataset.n_folds))
        available_repeats = set(range(dataset.n_repeats))
        selected_folds = [fold for fold in self.folds if fold in available_folds]
        selected_repeats = [repeat for repeat in self.repeats if repeat in available_repeats]

        for repeat in selected_repeats:
            for fold in selected_folds:
                split = prepare_dataset_split(
                    dataset,
                    repeat,
                    fold,
                    self.config.experiment,
                )
                split_exp_id = exp_id_with_dataset_split(self.exp_id, split)
                setup_logging(
                    log_file=f"experiment_unsupervised_context_selection_{split_exp_id}.log",
                    log_level=logging.INFO,
                    dataset_split_name=split.dataset_split_name,
                )
                self._set_results_file_for_split(split)
                logger.info("\n" + "#" * 100 + "\n" + "#" * 100 + "\n" + "#" * 100)
                logger.info(
                    "Dataset [%d/%d]: %s | Repeat: %s | Fold: %s | evaluations: %s",
                    i + 1,
                    n,
                    dataset.name,
                    repeat,
                    fold,
                    self.evaluations_basename,
                )
                logger.info("\n" + "#" * 100 + "\n" + "#" * 100 + "\n" + "#" * 100)
                self.eval_dataset_split(split)

        return None

    def run(self):

        benchmark = Benchmark(**self.config.benchmark)

        if not benchmark.num_of_filtered_datasets:
            raise ValueError(f"No matching datasets in {self.config.benchmark.suitename}")
        for i, dataset in enumerate(benchmark.get_datasets()):
            self.eval_dataset(dataset, i, benchmark.num_of_filtered_datasets)

        self.check_evaluator_coverage()

    def check_evaluator_coverage(self):
        """Keep individual failures for the paper's imputation protocol, but reject a failed stage."""
        missing = self.failed_evaluators - self.completed_evaluators
        if missing:
            raise RuntimeError(
                f"No successful evaluations for {', '.join(sorted(missing))}. "
                "Check the first model failure in the run log before resuming."
            )
        if self.failed_evaluators:
            logger.warning("Some model fits failed; see the run log: %s", sorted(self.failed_evaluators))

    def finish(self):
        self._save_pending_results("finishing experiment")
        self._save_pending_selections("finishing experiment")
        if self.wandb_run is not None:
            self.wandb_run.finish()


def setup_config(config):
    with open_dict(config):
        config.experiment.exp_id = str(
            config.experiment.get("exp_id", "")
        ).strip() or default_exp_id_for_suitename(config.benchmark.suitename)

        if config.experiment.device == "default":
            config.experiment.device = "cuda:0" if torch.cuda.is_available() else "cpu"

        config.results_folder = str(lucos_experiment_data_folder(config.experiment.exp_id))
        config.evaluations_basename = f"evaluations_{config.experiment.exp_id}"
    return config


@hydra.main(
    version_base=None,
    config_path=HYDRA_CONFIG_PATH,
    config_name="sample",
)
def main(config: DictConfig):

    config = setup_config(config)

    experiment = Experiment(config)
    try:
        experiment.run()
    finally:
        experiment.finish()


if __name__ == "__main__":
    main()
