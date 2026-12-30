import os

import numpy as np

import pandas as pd

from pathlib import Path


from lucos.utils.paths import project_folder, ckpt_folder

from lucos.utils.config_utils import get_obj_from_str

from lucos.utils.log_utils import NamedLoggingMixin

from lucos.utils.preprocessing import TabClustPFNPreprocesor

from types import SimpleNamespace

sup_str = {True: "Sup", False: "UnSup"}


def _import_torch():
    import torch

    return torch


def _cuda_available() -> bool:
    return _import_torch().cuda.is_available()


class Encoder(NamedLoggingMixin):
    # Encoders are the boundary between benchmark data and selection spaces:
    # they receive pandas DataFrames from datasets and return numpy arrays.

    @staticmethod
    def get_name(config):
        raise NotImplementedError("Subclasses should implement this method.")

    def __init__(self, **kwargs):
        self.name = self.get_name(kwargs)
        self.space_name = self.name.replace("Encoder", "Space")
        self.use_cache = bool(kwargs.get("use_cache", True))
        self.warn_if_not_using_cache = bool(kwargs.get("warn_if_not_using_cache", True))
        # Timing callers use this flag to distinguish a real encoding from a
        # projection restored from the on-disk embedding cache.
        self.loaded_from_cache = False
        self.supervised = kwargs.get("supervised", True)
        self.device = kwargs.get("device", "cuda:0") if _cuda_available() else "cpu"
        self.dataset = kwargs.get("dataset", None)

        if self.dataset is None:
            self.dataset = SimpleNamespace(
                dataset_split_name="unknown_dataset",
                suitename="unknown_suitename",
                categorical_cols=[],
                categorical_features_indices=(),
                cat_cols=[],
                num_cols=[],
                bin_cols=[],
            )
            self.ckpt_folder = None
            self.cache_path = None
            self.logwarning(
                "No dataset information provided. Caching will be disabled and some encoders may not work properly."
            )
        else:
            dataset_split_name = self.dataset.dataset_split_name
            if self.use_cache:
                # TODO: Include a configuration fingerprint in cache paths so each
                # cache can be traced to the encoder settings that produced it.
                self.ckpt_folder = ckpt_folder / "encoders" / self.name / self.dataset.suitename
                os.makedirs(self.ckpt_folder, exist_ok=True)
                self.cache_path = self.ckpt_folder / f"{dataset_split_name}.npy"
            else:
                self.ckpt_folder = None
                self.cache_path = None

        if self.use_cache:
            self.logdebug(
                "use_cache=True. Embedding cache load/save is enabled when dataset context is available."
            )
        elif self.warn_if_not_using_cache:
            self.logwarning(
                "use_cache=False. Embeddings will always be recomputed and cache I/O is disabled."
            )
        else:
            self.loginfo("use_cache=False. Embedding cache I/O is intentionally disabled.")

    def _can_use_cache(self) -> bool:
        return self.use_cache and self.cache_path is not None

    def fit(self, x_train=None, y_train=None, **kwargs):
        self.x_train = x_train
        self.y_train = y_train

    def _cache_path_for_split(self, split: str) -> Path | None:
        if not self._can_use_cache() or self.ckpt_folder is None:
            return None
        dataset_split_name = self.dataset.dataset_split_name
        return self.ckpt_folder / f"{dataset_split_name}_{split}.npy"

    def _load_cached_embeddings(self) -> np.ndarray | None:
        if not self._can_use_cache():
            if not self.use_cache:
                self.loginfo("Skipping cache load because use_cache=False. Embeddings will be recomputed.")
            return None
        if self.cache_path.exists():
            self.loginfo("Loading precomputed encodings from %s", self.cache_path)
            self.output = np.load(self.cache_path)
            self.loaded_from_cache = True
            return self.output
        return None

    def _save_cached_embeddings(self, output: np.ndarray) -> None:
        if not self._can_use_cache():
            return
        np.save(self.cache_path, output)
        self.loginfo("Encodings saved to %s", self.cache_path)

    def _load_cached_split_embeddings(self, split: str) -> np.ndarray | None:
        # This is used for PCA and t-SNE
        if not self._can_use_cache():
            if not self.use_cache:
                self.loginfo(
                    "Skipping %s cache load because use_cache=False. Embeddings will be recomputed.",
                    split,
                )
            return None
        cache_path = self._cache_path_for_split(split)
        if cache_path is None:
            return None
        if cache_path.exists():
            self.loginfo("Loading %s encodings from %s", split, cache_path)
            self.output = np.load(cache_path)
            return self.output
        return None

    def _save_cached_split_embeddings(self, output: np.ndarray, split: str) -> None:
        # This is used for PCA and t-SNE
        if not self._can_use_cache():
            return
        cache_path = self._cache_path_for_split(split)
        if cache_path is None:
            return
        np.save(cache_path, output)
        self.loginfo("%s encodings saved to %s", split, cache_path)

    def fit_transform_with_test(self, x_train, x_test):

        original_split_name = self.dataset.dataset_split_name
        self.dataset.dataset_split_name = f"{original_split_name}_train_test"

        train_idx = np.arange(len(x_train))
        test_idx = np.arange(len(x_train), len(x_train) + len(x_test))

        X_all = pd.concat([x_train, x_test], axis=0).reset_index(drop=True)
        Z_all = self.fit_transform(X_all)

        Z_train = Z_all[train_idx]
        Z_test = Z_all[test_idx]

        self.dataset.dataset_split_name = original_split_name

        return Z_train, Z_test


class OriginalSpaceEncoder(Encoder):
    # Original space still follows the encoder contract: pd.DataFrame in,
    # np.ndarray out. The configured preprocessor performs the actual conversion.
    @staticmethod
    def get_name(config):
        configured_name = config.get("name")
        if configured_name is not None:
            return str(configured_name)

        preprocessor = config.get("preprocessor")
        if getattr(preprocessor, "standardize_numeric", None) is False:
            return "OriginalEncoderNoStd"
        return "OriginalEncoder"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if kwargs.get("name") is not None:
            self.logwarning(
                "Encoder name overridden through configuration: using '%s' instead of the automatically derived name.",
                self.name,
            )
        preprocessor = kwargs.get("preprocessor", None)
        if isinstance(preprocessor, str):
            preprocessor = get_obj_from_str(preprocessor)(dataset=self.dataset)
        elif isinstance(preprocessor, type):
            preprocessor = preprocessor(dataset=self.dataset)
        self.preprocessor = preprocessor

    def transform(self, X, **kwargs):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OriginalSpaceEncoder only accepts pandas DataFrame inputs.")
        if self.preprocessor is None:
            return X.values.astype(np.float32)
        return self.preprocessor.transform(X)

    def fit(self, x_train=None, y_train=None, **kwargs):
        super().fit(x_train=x_train, y_train=y_train, **kwargs)
        if x_train is not None and self.preprocessor is not None:
            self.preprocessor.fit(x_train, y_train)
        return self

    def fit_transform(self, X, y=None, **kwargs):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OriginalSpaceEncoder only accepts pandas DataFrame inputs.")
        if self.preprocessor is None:
            return X.values.astype(np.float32)
        return self.preprocessor.fit_transform(X, y)


class TabClustPFNEncoder(Encoder):
    """
    It encoded all datasets in a reasonable time, except MNIST, which took 13 minutes
    """

    # TabClustPFN consumes benchmark DataFrames and emits row embeddings as a numpy array.
    @staticmethod
    def get_name(config):
        configured_name = config.get("name")
        if configured_name is not None:
            return str(configured_name)
        return "TabClustPFNEncoder"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if kwargs.get("name") is not None:
            self.logwarning(
                "Encoder name overridden through configuration: using '%s' instead of the automatically derived name.",
                self.name,
            )
        self.supervised = False
        self.device = kwargs.get("device", "cuda:0")
        if "cuda" in str(self.device) and not _cuda_available():
            self.device = "cpu"

        default_checkpoint = project_folder / "checkpoints" / "TabClustPFN" / "step-10000.ckpt"
        self.checkpoint_path = Path(kwargs.get("checkpoint_path", str(default_checkpoint)))
        self.num_clusters = kwargs.get("num_clusters", None)
        self.predict_k = kwargs.get("predict_k", self.num_clusters is None)
        self.categorical_encoding = kwargs.get("categorical_encoding", "label")
        self.nan_strategy = kwargs.get("nan_strategy", "zero")
        self.normalization = kwargs.get("normalization", "z-norm")
        self.remove_zero_variance = kwargs.get("remove_zero_variance", True)

        self.model = None
        self.preprocessor = TabClustPFNPreprocesor(
            categorical_encoding=self.categorical_encoding,
            nan_strategy=self.nan_strategy,
            normalization=self.normalization,
            remove_zero_variance=self.remove_zero_variance,
        )
        self.max_classes = None

    def _ensure_tabclust_imports(self):
        import importlib
        import sys

        tabclust_root = project_folder / "libs" / "TabClustPFN"
        tabclust_root_str = str(tabclust_root)
        if tabclust_root_str not in sys.path:
            sys.path.insert(0, tabclust_root_str)

        tabcluster_module = importlib.import_module("model.tabcluster")
        TabClusterIMAB = getattr(tabcluster_module, "TabClusterIMAB")
        return TabClusterIMAB

    def _load_model(self):
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"TabClustPFN checkpoint not found: {self.checkpoint_path}. "
                "Provide encoder.params.checkpoint_path in the config."
            )

        TabClusterIMAB = self._ensure_tabclust_imports()
        torch = _import_torch()

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)

        if "config" not in checkpoint or "state_dict" not in checkpoint:
            raise ValueError(f"Invalid TabClustPFN checkpoint: {self.checkpoint_path}")

        model = TabClusterIMAB(**checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.to(self.device)
        model.eval()

        self.model = model
        self.max_classes = int(getattr(model, "max_classes", 10))

    def fit(self, x_train, y_train, **kwargs):
        super().fit(x_train, y_train, **kwargs)
        if self.model is None or self.preprocessor is None:
            self._load_model()

    @staticmethod
    def _to_dataframe(X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        if isinstance(X, np.ndarray):
            if X.ndim == 1:
                X = X.reshape(-1, 1)
            return pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])])
        return pd.DataFrame(np.asarray(X))

    def _preprocess(self, X):
        torch = _import_torch()
        X_df = self._to_dataframe(X)
        X_np = self.preprocessor.fit_transform(X_df)
        X_tensor = torch.from_numpy(X_np.astype(np.float64)).float().to(self.device).unsqueeze(0)
        return X_tensor

    def fit_transform(self, X, **kwargs):
        super().fit(X, y_train=None, **kwargs)

        cached = self._load_cached_embeddings()
        if cached is not None:
            return cached

        if self.model is None or self.preprocessor is None:
            self._load_model()

        X_tensor = self._preprocess(X)
        torch = _import_torch()

        with torch.no_grad():
            col_embeddings = self.model.col_embedder(X_tensor)
            row_representations = self.model.row_interactor(col_embeddings)

        self.output = row_representations.squeeze(0).detach().cpu().numpy().astype(np.float32)
        self._save_cached_embeddings(self.output)
        return self.output
