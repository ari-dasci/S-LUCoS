import os

from time import perf_counter

from abc import ABC


import numpy as np

from lucos.utils.preprocessing import (
    BasicPreprocessor,
    ConstantFeatureDropper,
    OrdinalEncodingPreprocessor,
)

from lucos.utils.paths import ckpt_folder

from lucos.utils.log_utils import NamedLoggingMixin

from lucos.utils.evaluation import _to_numpy, _align_logits, _safe_auc

from lucos.unsupervised_context_selection.experiment_utils import EvaluationContext


class Evaluator(NamedLoggingMixin, ABC):
    metrics = ["AUC", "ACC", "F1", "BalACC"]
    prediction_time_metric = "PredictionTime"
    preprocessor_cls = BasicPreprocessor

    @classmethod
    def get_name(cls, **params):
        return str(params.get("name") or cls.__name__)

    @classmethod
    def get_metrics(cls, **params):
        metrics = list(cls.metrics)
        if cls.prediction_time_metric not in metrics:
            metrics.append(cls.prediction_time_metric)
        return metrics

    def __init__(
        self,
        device="cpu",
        split=None,
        name=None,
        use_checkpoint=False,
        **params,
    ):
        self.device = device
        self.split = split
        self.categorical_features_indices = () if split is None else split.categorical_features_indices
        self._dataset_categorical_features_indices = self.categorical_features_indices
        self.params = params
        self.model_ = None
        self.name = name or self.__class__.get_name(**params)
        self.metrics = self.__class__.get_metrics(**params)
        self.use_checkpoint = bool(use_checkpoint)
        self.feature_preprocessor = ConstantFeatureDropper()
        self.preprocessor = None

    @staticmethod
    def _normalize_checkpoint_value(value):
        return "none" if value is None else str(value)

    def _checkpoint_file_path(self, context: EvaluationContext):
        return (
            ckpt_folder
            / "evaluators"
            / str(context.instance_selection_space)
            / str(context.instance_selection_algorithm)
            / str(self.name)
            / str(context.suitename)
            / f"{context.dataset_name}_rep{context.repeat}_fold{context.fold}.npz"
        )

    def _checkpoint_entry_key(self, context: EvaluationContext):
        parts = [
            context.dataset_name,
            str(context.repeat),
            str(context.fold),
            str(context.instance_selection_space),
            str(context.instance_selection_algorithm),
            str(int(context.n_selected_samples)),
            self._normalize_checkpoint_value(context.random_state),
        ]
        return "|".join(parts)

    def _load_logits_from_checkpoint(self, context: EvaluationContext):
        checkpoint_path = self._checkpoint_file_path(context)

        if not checkpoint_path.exists():
            return None

        entry_key = self._checkpoint_entry_key(context)

        try:
            entries = self._load_npz_checkpoint_entries(checkpoint_path)
        except Exception as error:
            self.logwarning("Could not read checkpoint %s (%s).", checkpoint_path, error)
            return None

        entry = entries.get(entry_key)
        if entry is None:
            return None

        logits, class_labels = entry
        if logits.ndim != 2 or class_labels.ndim != 1 or logits.shape[1] != len(class_labels):
            self.logwarning("Invalid checkpoint entry in %s for key %s.", checkpoint_path, entry_key)
            return None

        self.loginfo("Loaded evaluator logits from checkpoint: %s | key=%s", checkpoint_path, entry_key)
        return logits, class_labels

    @staticmethod
    def _checkpoint_class_labels_array(class_labels):
        labels = np.asarray(class_labels)
        if labels.dtype == object:
            labels = labels.astype(str)
        return labels

    @staticmethod
    def _load_npz_checkpoint_entries(checkpoint_path):
        entries = {}
        with np.load(checkpoint_path, allow_pickle=False) as payload:
            if "__keys__" not in payload:
                return entries

            keys = payload["__keys__"].astype(str).tolist()
            for idx, entry_key in enumerate(keys):
                logits_name = f"logits_{idx}"
                class_labels_name = f"class_labels_{idx}"
                if logits_name not in payload or class_labels_name not in payload:
                    continue
                entries[entry_key] = (
                    np.asarray(payload[logits_name], dtype=float),
                    np.asarray(payload[class_labels_name]),
                )
        return entries

    @staticmethod
    def _write_npz_checkpoint_entries(checkpoint_path, entries):
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = checkpoint_path.with_name(f".{checkpoint_path.stem}.{os.getpid()}.tmp.npz")

        keys = list(entries.keys())
        payload = {"__keys__": np.asarray(keys, dtype=str)}
        for idx, entry_key in enumerate(keys):
            logits, class_labels = entries[entry_key]
            payload[f"logits_{idx}"] = np.asarray(logits, dtype=np.float32)
            payload[f"class_labels_{idx}"] = Evaluator._checkpoint_class_labels_array(class_labels)

        np.savez(tmp_path, **payload)
        tmp_path.replace(checkpoint_path)

    def _save_logits_to_checkpoint(
        self,
        context: EvaluationContext,
        logits,
        class_labels,
    ):
        checkpoint_path = self._checkpoint_file_path(context)
        entry_key = self._checkpoint_entry_key(context)

        entries = {}
        if checkpoint_path.exists():
            try:
                entries = self._load_npz_checkpoint_entries(checkpoint_path)
            except Exception as error:
                self.logwarning(
                    "Could not read existing checkpoint %s before saving (%s). Recreating it.",
                    checkpoint_path,
                    error,
                )

        entries[entry_key] = (
            np.asarray(logits, dtype=np.float32),
            self._checkpoint_class_labels_array(class_labels),
        )
        self._write_npz_checkpoint_entries(checkpoint_path, entries)

        self.logdebug("Saved evaluator logits checkpoint: key=%s", entry_key)

    def _compute_metrics(self, y_train, y_test, logits, class_labels):
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

        all_classes = np.unique(np.concatenate([_to_numpy(y_train), _to_numpy(y_test)]))
        logits = _align_logits(logits, class_labels, all_classes)

        y_true = _to_numpy(y_test)
        y_pred = all_classes[np.argmax(logits, axis=1)]

        return {
            "AUC": _safe_auc(y_true, logits, all_classes),
            "ACC": float(accuracy_score(y_true, y_pred)),
            "F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "BalACC": float(balanced_accuracy_score(y_true, y_pred)),
        }

    def _add_prediction_time_metric(self, metrics, prediction_time_seconds):
        metrics = dict(metrics)
        metrics[self.prediction_time_metric] = (
            None if prediction_time_seconds is None else float(prediction_time_seconds)
        )
        return metrics

    def eval(
        self,
        x_train,
        y_train,
        x_test,
        y_test,
        *,
        context: EvaluationContext,
    ):
        probas, class_labels, predict_time = self.fit_and_predict_proba_with_checkpoint(
            x_train,
            y_train,
            x_test,
            context=context,
        )
        metrics = self._compute_metrics(y_train, y_test, probas, class_labels)
        return self._add_prediction_time_metric(metrics, predict_time)

    def _fit_feature_preprocessor(self, x_train, y_train=None):
        x_train = self.feature_preprocessor.fit_transform(x_train, y_train)
        self.categorical_features_indices = self.feature_preprocessor.remap_feature_indices(
            self._dataset_categorical_features_indices
        )
        if self.feature_preprocessor.dropped_feature_names_:
            self.logdebug(
                "Dropped %d constant feature(s) from the selected context and test data: %s",
                len(self.feature_preprocessor.dropped_feature_names_),
                list(self.feature_preprocessor.dropped_feature_names_),
            )
        return x_train

    def fit(self, x_train, y_train):
        x_train = self._fit_feature_preprocessor(x_train, y_train)
        self._prepare_preprocessor(x_train)
        x_train = self.preprocessor.fit_transform(x_train, y_train)
        self.model_ = self._build_model(x_train, y_train)
        self.model_.fit(x_train, y_train)
        return self

    def _prepare_preprocessor(self, x_train):
        reference_X = x_train
        if self.split is not None:
            reference_X = self.feature_preprocessor.transform(self.split.x_train)
        self.preprocessor = self.preprocessor_cls(
            reference_X=reference_X,
            categorical_features_indices=self.categorical_features_indices,
        )

    def predict_proba(self, x_test):
        x_test = self.feature_preprocessor.transform(x_test)
        x_test = self.preprocessor.transform(x_test)
        logits = self.model_.predict_proba(x_test)
        return logits

    def get_class_labels(self, y_train):
        return getattr(self.model_, "classes_", np.unique(_to_numpy(y_train)))

    def fit_and_predict_proba_with_checkpoint(
        self,
        x_train,
        y_train,
        x_test,
        *,
        context: EvaluationContext,
    ):
        if self.use_checkpoint:
            cached = self._load_logits_from_checkpoint(context)
            if cached is not None:
                logits, class_labels = cached
                return logits, class_labels, None

        train_classes = np.unique(_to_numpy(y_train))

        if len(train_classes) == 1:
            # If training data has only one class, we cannot fit a model.
            # Return uniform logits for the single class.
            logits = np.ones((len(x_test), 1), dtype=float)
            class_labels = train_classes
            predict_time = 0.0
        else:
            # Standard case: fit the model and predict probabilities
            fit_predict_start = perf_counter()
            self.fit(x_train, y_train)
            logits = self.predict_proba(x_test)
            predict_time = perf_counter() - fit_predict_start
            class_labels = self.get_class_labels(y_train)

        if self.use_checkpoint:
            self._save_logits_to_checkpoint(context, logits, class_labels)
        return logits, class_labels, predict_time


class _SklearnProbabilityEvaluator(Evaluator):
    def _build_model(self, x_train, y_train):
        raise NotImplementedError


class TabPFNv2_5(_SklearnProbabilityEvaluator):
    preprocessor_cls = OrdinalEncodingPreprocessor

    def __init__(
        self,
        device="cpu",
        split=None,
        use_checkpoint=True,
        categorical_features_indices=None,
        **params,
    ):
        super().__init__(
            device=device,
            split=split,
            use_checkpoint=use_checkpoint,
            **params,
        )
        if categorical_features_indices is not None:
            self.categorical_features_indices = tuple(int(index) for index in categorical_features_indices)
            self._dataset_categorical_features_indices = self.categorical_features_indices

    def _tabpfn_classifier_kwargs(self):
        """Arguments that define the categorical-aware TabPFN v2.5 treatment."""
        return {
            "device": self.device,
            "n_estimators": self.params.get("n_estimators", 8),
            "ignore_pretraining_limits": True,
            "categorical_features_indices": self.categorical_features_indices,
        }

    def _build_model(self, x_train, y_train):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        num_train_classes = len(np.unique(_to_numpy(y_train)))
        if num_train_classes > 10:
            self.logwarning(
                "TabPFNv2.5 should not handle more than 10 classes (%s given). Running it anyway.",
                num_train_classes,
            )
        if x_train.shape[0] > 50000:
            self.logwarning(
                "TabPFNv2.5 should not handle more than 50000 samples (%s given). Running it anyway.",
                x_train.shape[0],
            )
        if x_train.shape[1] > 2000:
            self.logwarning(
                "TabPFNv2.5 should not handle more than 2000 features (%s given). Running it anyway.",
                x_train.shape[1],
            )
        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V2_5,
            **self._tabpfn_classifier_kwargs(),
        )


class TabPFNv3(TabPFNv2_5):
    def _build_model(self, x_train, y_train):
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3,
            device=self.device,
            n_estimators=self.params.get("n_estimators", 8),
            ignore_pretraining_limits=True,
            categorical_features_indices=self.categorical_features_indices,
        )


class TabFM(_SklearnProbabilityEvaluator):
    def __init__(
        self,
        device="cpu",
        split=None,
        use_checkpoint=True,
        backend="pytorch",
        model_checkpoint_path=None,
        model_use_cache=True,
        model_dtype="bfloat16",
        **params,
    ):
        super().__init__(
            device=device,
            split=split,
            use_checkpoint=use_checkpoint,
            backend=backend,
            model_checkpoint_path=model_checkpoint_path,
            model_use_cache=model_use_cache,
            model_dtype=model_dtype,
            **params,
        )
        self.backend = str(backend).lower()
        self.model_checkpoint_path = model_checkpoint_path
        self.model_use_cache = bool(model_use_cache)
        self.model_dtype = model_dtype

    @staticmethod
    def _normalize_torch_device(device):
        device = "cpu" if device is None else str(device)
        if device == "default":
            return None
        if device.startswith("cuda"):
            return device
        return "cpu" if device == "cpu" else device

    @staticmethod
    def _resolve_pytorch_dtype(dtype_name):
        if dtype_name is None or str(dtype_name).lower() in {"none", "float32", "fp32"}:
            return None

        import torch

        normalized_dtype = str(dtype_name).lower()
        if normalized_dtype in {"bfloat16", "bf16"}:
            return torch.bfloat16
        if normalized_dtype in {"float16", "fp16"}:
            return torch.float16
        raise ValueError(f"Unsupported TabFM PyTorch dtype: {dtype_name!r}")

    def _load_foundation_model(self):
        if self.backend == "pytorch":
            from tabfm import tabfm_v1_0_0_pytorch as tabfm_v1_0_0

            return tabfm_v1_0_0.load(
                model_type="classification",
                checkpoint_path=self.model_checkpoint_path,
                device=self._normalize_torch_device(self.device),
                dtype=self._resolve_pytorch_dtype(self.model_dtype),
                use_cache=self.model_use_cache,
            )

        if self.backend == "jax":
            from tabfm import tabfm_v1_0_0_jax as tabfm_v1_0_0

            return tabfm_v1_0_0.load(
                model_type="classification",
                checkpoint_path=self.model_checkpoint_path,
                use_cache=self.model_use_cache,
            )

        raise ValueError("TabFM backend must be 'pytorch' or 'jax'.")

    def _build_model(self, x_train, y_train):
        from tabfm import TabFMClassifier

        model_params = dict(self.params)
        for key in ("backend", "model_checkpoint_path", "model_use_cache", "model_dtype"):
            model_params.pop(key, None)

        model_params.setdefault("random_state", 42)
        model_params.setdefault("n_estimators", 8)

        return TabFMClassifier(
            model=self._load_foundation_model(),
            **model_params,
        )


class TabICLv2(_SklearnProbabilityEvaluator):
    def __init__(self, device="cpu", split=None, use_checkpoint=True, **params):
        super().__init__(device=device, split=split, use_checkpoint=use_checkpoint, **params)

    def _build_model(self, x_train, y_train):
        from tabicl import TabICLClassifier

        # Load TabICLv2 with the default parameters
        return TabICLClassifier(
            n_estimators=8,  # number of ensemble members, more = better but slower
            norm_methods=None,  # normalization methods to try
            feat_shuffle_method="latin",  # feature permutation strategy
            class_shuffle_method="shift",  # class permutation strategy
            outlier_threshold=4.0,  # z-score threshold for outlier detection and clipping
            softmax_temperature=0.9,  # temperature to control prediction confidence
            average_logits=True,  # average logits (True) or probabilities (False)
            support_many_classes=True,  # handle >10 classes automatically
            batch_size=8,  # ensemble members processed together, lower to save memory
            kv_cache=False,  # cache training data KV projections for faster repeated inference
            model_path=None,  # path to checkpoint, None downloads from Hugging Face
            allow_auto_download=True,  # auto-download checkpoint if not found locally
            checkpoint_version="tabicl-classifier-v2-20260212.ckpt",  # pretrained checkpoint version. TabICLv2
            device=None,  # inference device, None auto-selects CUDA or CPU; specify "mps" for Apple Silicon
            use_amp="auto",  # automatic mixed precision for faster inference
            use_fa3="auto",  # Flash Attention 3 for Hopper GPUs (e.g. H100)
            offload_mode="auto",  # automatically decide when to use cpu/disk offloading
            disk_offload_dir=None,  # directory for disk offloading
            random_state=42,  # random seed for reproducibility
            n_jobs=None,  # number of PyTorch threads for CPU inference
            verbose=False,  # print detailed information during inference
            inference_config=None,  # fine-grained inference control for advanced users
        )
