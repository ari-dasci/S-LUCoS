import logging
import os
import tempfile
from pathlib import Path
from time import perf_counter

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig, ListConfig, open_dict

from lucos.unsupervised_context_selection.experiment_utils import (
    default_exp_id_for_suitename,
    instantiate_encoder,
)
from lucos.utils.dataset import Benchmark
from lucos.utils.log_utils import setup_logging
from lucos.utils.paths import config_path, lucos_experiment_data_folder


logger = logging.getLogger("lucos")
HYDRA_CONFIG_PATH = str(config_path)
ENCODING_TIME_COLUMNS = [
    "dataset_name",
    "repeat",
    "fold",
    "encoder",
    "encoding_time",
]


class EncoderExperiment:
    """Materialize cached train projections without samplers or evaluators."""

    def __init__(self, config: DictConfig):
        self.config = config
        self.device = str(config.experiment.device)
        self.repeats = [int(repeat) for repeat in config.benchmark.repeats]
        self.folds = [int(fold) for fold in config.benchmark.folds]
        configured_exp_id = str(config.experiment.get("exp_id", "")).strip()
        self.experiment_id = configured_exp_id or default_exp_id_for_suitename(config.benchmark.suitename)
        self.encoding_results_folder = lucos_experiment_data_folder(self.experiment_id) / "raw" / "encoders"
        self.encoder_configs = config.get("encoders")
        if not isinstance(self.encoder_configs, (list, tuple, ListConfig)) or not self.encoder_configs:
            raise ValueError("The config must define a non-empty `encoders` list.")

    def _encoding_times_path(self, repeat: int, fold: int) -> Path:
        return self.encoding_results_folder / (
            f"encoding_times_{self.experiment_id}_rep{int(repeat)}_fold{int(fold)}.csv"
        )

    @staticmethod
    def _read_encoding_times(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return pd.DataFrame(columns=ENCODING_TIME_COLUMNS)
        try:
            times = pd.read_csv(path)
        except Exception as exc:
            logger.warning(
                "Could not read encoder timing CSV %s; continuing without it: %s",
                path,
                exc,
            )
            return None

        missing_columns = [column for column in ENCODING_TIME_COLUMNS if column not in times.columns]
        if missing_columns:
            logger.warning(
                "Encoder timing CSV %s is missing columns %s; leaving it unchanged.",
                path,
                missing_columns,
            )
            return None
        return times[ENCODING_TIME_COLUMNS].copy()

    def _record_encoding_time(
        self,
        *,
        dataset_name: str,
        repeat: int,
        fold: int,
        encoder_name: str,
        encoding_time: float,
    ) -> None:
        """Persist one actual encoding time, without affecting the experiment on I/O errors."""

        path = self._encoding_times_path(repeat, fold)
        try:
            times = self._read_encoding_times(path)
            if times is None:
                return
            existing = (
                times["dataset_name"].astype(str).eq(str(dataset_name))
                & pd.to_numeric(times["repeat"], errors="coerce").eq(int(repeat))
                & pd.to_numeric(times["fold"], errors="coerce").eq(int(fold))
                & times["encoder"].astype(str).eq(str(encoder_name))
            )
            if existing.any():
                logger.info(
                    "Updating encoding time for dataset=%s, repeat=%s, fold=%s, encoder=%s.",
                    dataset_name,
                    repeat,
                    fold,
                    encoder_name,
                )
                times.loc[existing, "encoding_time"] = float(encoding_time)
            else:
                row = pd.DataFrame(
                    [
                        {
                            "dataset_name": str(dataset_name),
                            "repeat": int(repeat),
                            "fold": int(fold),
                            "encoder": str(encoder_name),
                            "encoding_time": float(encoding_time),
                        }
                    ],
                    columns=ENCODING_TIME_COLUMNS,
                )
                times = row if times.empty else pd.concat([times, row], ignore_index=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                suffix=".csv",
                prefix=f".{path.stem}_",
                dir=path.parent,
                delete=False,
                encoding="utf-8",
            ) as temp_file:
                temp_path = Path(temp_file.name)
                times.to_csv(temp_file, index=False)
            os.replace(temp_path, path)

            logger.info("Saved encoder timing to %s", path)
        except Exception as exc:
            logger.warning(
                "Could not save encoder timing for dataset=%s, repeat=%s, fold=%s, encoder=%s; continuing: %s",
                dataset_name,
                repeat,
                fold,
                encoder_name,
                exc,
            )
            if "temp_path" in locals() and temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass

    def compute_dataset_split(self, dataset, repeat: int, fold: int) -> None:
        x_train, _, _, _ = dataset.get_data_of_split(fold=fold, repeat=repeat)
        logger.info(
            "Computing encoders for dataset=%s, repeat=%s, fold=%s",
            dataset.name,
            repeat,
            fold,
        )

        for encoder_config in self.encoder_configs:
            encoder = instantiate_encoder(
                encoder_config,
                device=self.device,
                dataset=dataset,
            )
            if bool(getattr(encoder, "supervised", False)):
                raise ValueError(
                    f"Encoder {encoder.name} is supervised; this projection-only "
                    "runner supports unsupervised encoders only."
                )
            if not bool(getattr(encoder, "use_cache", False)):
                raise ValueError(
                    f"Encoder {encoder.name} has use_cache=False; there would be no "
                    "projection artifact to persist."
                )
            if not hasattr(encoder, "fit_transform"):
                raise TypeError(f"Encoder {encoder.name} does not implement fit_transform().")

            encoding_start = perf_counter()
            projection = encoder.fit_transform(x_train)
            encoding_time = perf_counter() - encoding_start
            if projection is None or len(projection) != len(x_train):
                raise RuntimeError(
                    f"Encoder {encoder.name} returned an invalid projection for "
                    f"{dataset.name}: {None if projection is None else len(projection)}/"
                    f"{len(x_train)} rows."
                )

            cache_path = getattr(encoder, "cache_path", None)
            if cache_path is None or not cache_path.exists():
                raise RuntimeError(
                    f"Encoder {encoder.name} did not persist its projection for "
                    f"dataset={dataset.name}, repeat={repeat}, fold={fold}."
                )
            if bool(getattr(encoder, "loaded_from_cache", False)):
                logger.info(
                    "Projection loaded from cache; not recording encoding time for %s.",
                    encoder.name,
                )
            else:
                self._record_encoding_time(
                    dataset_name=dataset.name,
                    repeat=repeat,
                    fold=fold,
                    encoder_name=encoder.name,
                    encoding_time=encoding_time,
                )
            logger.info("Projection ready: %s", cache_path)

    def run(self) -> None:
        benchmark = Benchmark(**self.config.benchmark)
        if not benchmark.num_of_filtered_datasets:
            raise ValueError(f"No matching datasets in {self.config.benchmark.suitename}")
        for dataset in benchmark.get_datasets():
            selected_repeats = [repeat for repeat in self.repeats if repeat < dataset.n_repeats]
            selected_folds = [fold for fold in self.folds if fold < dataset.n_folds]
            for repeat in selected_repeats:
                for fold in selected_folds:
                    self.compute_dataset_split(dataset, repeat, fold)


@hydra.main(
    version_base=None,
    config_path=HYDRA_CONFIG_PATH,
    config_name="encode",
)
def main(config: DictConfig) -> None:
    setup_logging(
        log_file="encode.log",
        log_level=logging.INFO,
    )
    with open_dict(config):
        if str(config.experiment.device) == "default":
            config.experiment.device = "cuda:0" if torch.cuda.is_available() else "cpu"

    logger.info("Using device: %s", config.experiment.device)
    EncoderExperiment(config).run()


if __name__ == "__main__":
    main()
