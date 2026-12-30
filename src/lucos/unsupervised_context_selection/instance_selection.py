import os

import json

import copy

from dataclasses import dataclass

from time import perf_counter

import numpy as np

from types import SimpleNamespace


from sklearn.utils import resample

from lucos.utils.log_utils import NamedLoggingMixin

from lucos.utils.paths import ckpt_folder


@dataclass(frozen=True)
class SelectionResult:
    selected_indices: np.ndarray
    selection_time: float | None
    loaded_from_cache: bool


class UnderSampler(NamedLoggingMixin):
    # Samplers receive encoded selection spaces only: numpy arrays in, indices
    # or numpy-array slices out. DataFrame preprocessing belongs in encoders.

    @staticmethod
    def get_name(**kwargs):
        raise NotImplementedError("Subclasses should implement this method.")

    @classmethod
    def get_short_name(cls, **kwargs):
        """Return a concise log label while preserving the full method name."""
        name = cls.get_name(**kwargs)
        return name.replace("UnderSampler", "").replace("Sampler", "")

    def __init__(
        self,
        space_name=None,
        dataset=None,
        use_cache=True,
        log_cache_status=True,
        log_selection_status=True,
        **kwargs,
    ):
        self.verbose = False
        self.dataset = dataset
        self.space_name = space_name
        self.use_cache = bool(use_cache)
        self.log_cache_status = bool(log_cache_status)
        self.log_selection_status = bool(log_selection_status)
        self.name = self.get_name(**kwargs)
        self.short_name = self.get_short_name(**kwargs)

        if space_name is None or dataset is None:
            self.ckpt_folder = None
            self.checkpoint_file = None
            msg = "No checkpoints will be saved & loaded for this instance selection method."
            if space_name is None:
                msg = "Instantiated with no space name. " + msg
            if dataset is None:
                self.dataset = SimpleNamespace(
                    dataset_split_name="unknown_dataset",
                    suitename="unknown_suitename",
                    categorical_cols=[],
                    categorical_features_indices=(),
                    cat_cols=[],
                    num_cols=[],
                    bin_cols=[],
                )
                msg = "Instantiated with no dataset information. " + msg
            self.logwarning(msg)
        else:
            dataset_split_name = self.dataset.dataset_split_name
            self.ckpt_folder = (
                ckpt_folder / "Undersampling" / self.space_name / self.name / self.dataset.suitename
            )
            self.checkpoint_file = self.ckpt_folder / f"{dataset_split_name}.json"
            self.ckpt_folder.mkdir(parents=True, exist_ok=True)

        if self.log_cache_status:
            if self.use_cache:
                self.logdebug(
                    "use_cache=True. Selection checkpoints are enabled when path context is available."
                )
            else:
                self.logwarning(
                    "use_cache=False. Selection will always be recomputed and checkpoints will not be loaded/saved."
                )

    @staticmethod
    def _as_feature_array(X, dtype=np.float32):
        # Samplers operate after encoders, so they only accept numeric feature arrays.
        if not isinstance(X, np.ndarray):
            raise TypeError(
                "UnderSamplers only accept numpy.ndarray inputs. Encoders must convert DataFrames first."
            )
        features = X.astype(dtype, copy=False)
        if features.ndim == 1:
            features = features.reshape(-1, 1)
        return features

    @classmethod
    def _validate_selection_inputs(cls, X, y=None):
        # Sampler public methods use numpy arrays for both encoded features and optional labels.
        X = cls._as_feature_array(X)
        if y is not None and not isinstance(y, np.ndarray):
            raise TypeError("UnderSamplers only accept numpy.ndarray labels when y is provided.")
        return X, y

    def _cache_ready(self):
        return self.space_name is not None and self.checkpoint_file is not None

    def _try_load_cached_indices(self, mode, n_samples, random_state, n_total):
        if not self.use_cache:
            return None

        if not self._cache_ready():
            self.logdebug(
                "select_instances called without complete checkpoint context. "
                "Selection will be computed without loading/saving checkpoints.",
            )
            return None
        start = perf_counter()
        selected_indxs = self._load_selected_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
        )
        end = perf_counter()
        if selected_indxs is not None:
            self.loginfo(
                "Loaded selection from checkpoint in %.3fs. (space=%s, mode=%s, n_samples=%s, seed=%s)",
                end - start,
                self.space_name,
                mode,
                n_samples,
                random_state,
            )
        return selected_indxs

    def _maybe_store_indices(self, mode, n_samples, random_state, n_total, selected_indxs):
        if not self.use_cache or not self._cache_ready():
            return
        self._store_selected_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            selected_indxs=selected_indxs,
        )

    def _get_or_compute_indices(self, mode, n_samples, random_state, n_total, compute_fn):
        selected_indxs = self._try_load_cached_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
        )
        if selected_indxs is not None:
            return SelectionResult(
                selected_indices=selected_indxs,
                selection_time=None,
                loaded_from_cache=True,
            )

        if self.log_selection_status:
            self.loginfo(
                "computing selection (mode=%s, n_samples=%s, seed=%s, use_cache=%s)",
                mode,
                n_samples,
                random_state,
                self.use_cache,
            )
        selection_start = perf_counter()
        computed = compute_fn()
        compute_time = perf_counter() - selection_start
        if isinstance(computed, SelectionResult):
            selected_indxs = computed.selected_indices
            selection_time = computed.selection_time
        else:
            selected_indxs = computed
            selection_time = compute_time
        self._maybe_store_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            selected_indxs=selected_indxs,
        )
        total_time = perf_counter() - selection_start
        if self.log_selection_status:
            self.loginfo(
                "computed selection in %.3fs (total with checkpoint save %.3fs; mode=%s, n_samples=%s, seed=%s)",
                compute_time,
                total_time,
                mode,
                n_samples,
                random_state,
            )
        return SelectionResult(
            selected_indices=np.asarray(selected_indxs, dtype=int),
            selection_time=selection_time,
            loaded_from_cache=False,
        )

    def _load_checkpoint(self):
        if self.checkpoint_file is None or not self.checkpoint_file.exists():
            return {}
        try:
            with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("checkpoint root must be an object")
            selection_maps = []
            if "selections" in data:
                selections = data["selections"]
                if not isinstance(selections, dict):
                    raise ValueError("legacy checkpoint 'selections' must be an object")
                for modes in selections.values():
                    if not isinstance(modes, dict):
                        raise ValueError("legacy checkpoint spaces must contain mode objects")
                    selection_maps.extend(modes.values())
            else:
                selection_maps.append(data)

            for selection_map in selection_maps:
                if not isinstance(selection_map, dict):
                    raise ValueError("checkpoint mode must contain a size map")
                for n_key, seeds in selection_map.items():
                    if str(int(n_key)) != n_key or not isinstance(seeds, dict):
                        raise ValueError("checkpoint does not use the size -> seed -> indices format")
                    for seed_key, indices in seeds.items():
                        if str(int(seed_key)) != seed_key or not isinstance(indices, list):
                            raise ValueError("checkpoint does not use the size -> seed -> indices format")
            return data
        except Exception as e:
            self.logwarning(
                "Could not read checkpoint %s. Recreating it. Error: %s",
                self.checkpoint_file,
                e,
            )
            return {}

    def _save_checkpoint(self, data):
        if self.checkpoint_file is None:
            return
        tmp_file = self.checkpoint_file.with_suffix(self.checkpoint_file.suffix + ".tmp")
        with open(tmp_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        tmp_file.replace(self.checkpoint_file)

    def _load_selected_indices(self, mode, n_samples, random_state, n_total):
        data = self._load_checkpoint()
        mode = str(mode)
        n_key = str(int(n_samples))
        seed_key = str(int(random_state))

        selection_map = self._checkpoint_selection_map(data, mode=mode)
        selected_indxs = selection_map.get(n_key, {}).get(seed_key)

        if selected_indxs is None:
            return None

        selected_indxs = np.asarray(selected_indxs, dtype=int)
        if selected_indxs.ndim != 1:
            self.logwarning(
                "Checkpoint indices have an invalid shape in %s. Recomputing selection.",
                self.checkpoint_file,
            )
            return None

        is_binary_mask = len(selected_indxs) == int(n_total) and np.all(
            np.isin(np.unique(selected_indxs), [0, 1])
        )
        normalized_indxs = self._normalize_selected_indices(selected_indxs, n_total)
        if len(normalized_indxs) != int(n_samples) or (
            not is_binary_mask and len(normalized_indxs) != len(selected_indxs)
        ):
            self.logwarning(
                "Checkpoint selection size mismatch for %s "
                "(expected %s unique valid indices, got %s). Recomputing selection.",
                self.checkpoint_file,
                n_samples,
                len(normalized_indxs),
            )
            return None

        return normalized_indxs

    def _store_selected_indices(self, mode, n_samples, random_state, n_total, selected_indxs):
        data = self._load_checkpoint()
        mode = str(mode)
        n_key = str(int(n_samples))
        seed_key = str(int(random_state))

        selected_indxs = self._normalize_selected_indices(selected_indxs, n_total)

        selection_map = self._checkpoint_selection_map(data, mode=mode, create=True)
        by_n = selection_map.setdefault(n_key, {})
        by_n[seed_key] = selected_indxs.tolist()

        self._save_checkpoint(data)

    def _checkpoint_selection_map(self, data, mode, create=False):
        """Return the size map from either current or legacy checkpoint schemas."""
        if "selections" not in data:
            return data
        selections = data["selections"]
        if create:
            by_space = selections.setdefault(str(self.space_name), {})
            return by_space.setdefault(str(mode), {})
        return selections.get(str(self.space_name), {}).get(str(mode), {})

    @staticmethod
    def _normalize_selected_indices(selected, n_total):
        # Normalize selector output to always return unique and valid indices.
        # If it receives a binary mask (0/1) of length n_total, convert it to indices.
        selected = np.asarray(selected)
        if selected.ndim == 0:
            selected = selected.reshape(1)

        if selected.shape[0] == n_total:
            unique_values = np.unique(selected)
            if np.all(np.isin(unique_values, [0, 1])):
                return np.where(selected.astype(np.uint8) == 1)[0]

        selected = selected.astype(int)
        selected = selected[(selected >= 0) & (selected < n_total)]
        return np.unique(selected)

    @classmethod
    def _normalize_selection_result(cls, result, n_total):
        return SelectionResult(
            selected_indices=cls._normalize_selected_indices(
                result.selected_indices,
                n_total,
            ),
            selection_time=result.selection_time,
            loaded_from_cache=result.loaded_from_cache,
        )

    @staticmethod
    def _computed_selection_result(selected_indices, selection_start):
        return SelectionResult(
            selected_indices=np.asarray(selected_indices, dtype=int),
            selection_time=perf_counter() - selection_start,
            loaded_from_cache=False,
        )

    @staticmethod
    def extract_selection_map(checkpoint_data):
        return checkpoint_data if isinstance(checkpoint_data, dict) else {}


class AllSampler(UnderSampler):
    @staticmethod
    def get_name(**kwargs):
        return "All"

    def __init__(self, space_name=None, dataset=None, **kwargs):
        kwargs.pop("use_cache", None)
        kwargs.pop("log_cache_status", None)
        super().__init__(
            space_name=space_name,
            dataset=dataset,
            use_cache=False,
            log_cache_status=False,
            **kwargs,
        )

    def select_instances(
        self,
        X,
        y=None,
        n_samples=None,
        random_state=None,
    ):
        selection_start = perf_counter()
        return self._computed_selection_result(
            np.arange(len(X), dtype=int),
            selection_start,
        )


class RandomUnderSampler(UnderSampler):
    @staticmethod
    def get_name(mode, **kwargs):
        return "RandomUnderSampler" + mode

    def __init__(self, space_name=None, dataset=None, mode="Unsupervised", use_cache=True, **kwargs):
        super().__init__(space_name=space_name, dataset=dataset, mode=mode, use_cache=use_cache, **kwargs)
        assert mode in ["Min1PerClass", "Balanced", "Unsupervised"]
        self.mode = mode

    @staticmethod
    def _compute_balanced_indices(y_np, n_samples, random_state):
        rng = np.random.RandomState(random_state)
        classes = np.unique(y_np)
        class_to_indices = {c: np.where(y_np == c)[0] for c in classes}
        class_to_target = {c: min(len(class_to_indices[c]), n_samples // len(classes)) for c in classes}

        remaining = n_samples - sum(class_to_target.values())
        while remaining > 0:
            eligible_classes = [c for c in classes if class_to_target[c] < len(class_to_indices[c])]
            if not eligible_classes:
                break

            rng.shuffle(eligible_classes)
            eligible_classes.sort(
                key=lambda c: len(class_to_indices[c]) - class_to_target[c],
                reverse=True,
            )

            progress = False
            for class_label in eligible_classes:
                if remaining == 0:
                    break
                if class_to_target[class_label] >= len(class_to_indices[class_label]):
                    continue
                class_to_target[class_label] += 1
                remaining -= 1
                progress = True

            if not progress:
                break

        selected_indxs = []
        for class_label in classes:
            n_class_samples = class_to_target[class_label]
            if n_class_samples == 0:
                continue
            selected_indxs.append(
                rng.choice(class_to_indices[class_label], size=n_class_samples, replace=False)
            )

        if not selected_indxs:
            return np.array([], dtype=int)

        selected_indxs = np.concatenate(selected_indxs).astype(int)
        rng.shuffle(selected_indxs)
        return selected_indxs

    def _compute_selected_indices(self, n_samples, n_total, random_state, y=None):
        if n_samples >= n_total:
            return np.arange(n_total)

        if self.mode == "Unsupervised":
            return resample(
                np.arange(n_total), n_samples=n_samples, replace=False, random_state=random_state
            )

        assert y is not None, "y cannot be None when mode is not 'Unsupervised'"

        classes = np.unique(y)
        if n_samples < len(classes):
            self.logwarning(
                f"Requested n_samples={n_samples} is lower than number of classes={len(classes)}. "
                "Falling back to plain random sampling without per-class guarantee."
            )
            return resample(
                np.arange(n_total), n_samples=n_samples, replace=False, random_state=random_state
            )

        if self.mode == "Min1PerClass":
            selected_indxs = np.array([], dtype=int)
            for c in classes:
                class_indxs = np.where(np.asarray(y) == c)[0]
                selected_indxs = np.concatenate(
                    [selected_indxs, resample(class_indxs, n_samples=1, random_state=random_state)]
                )

            n_samples_left = n_samples - len(selected_indxs)
            if n_samples_left > 0:
                not_selected_indsx = np.setdiff1d(np.arange(n_total), selected_indxs)
                selected_indxs = np.concatenate(
                    [
                        selected_indxs,
                        resample(
                            not_selected_indsx,
                            n_samples=n_samples_left,
                            replace=False,
                            random_state=random_state,
                        ),
                    ]
                )

            return selected_indxs
        if self.mode == "Balanced":
            return self._compute_balanced_indices(
                y_np=y,
                n_samples=n_samples,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown mode {self.mode} for RandomUnderSampler")

    def select_instances(self, X, y=None, n_samples=None, random_state=42):
        """
        Selects random instances from an encoded numpy feature array.
        Returns the selected row indices.
        """
        X, y = self._validate_selection_inputs(X, y)
        n_total = X.shape[0]
        selection_result = self._get_or_compute_indices(
            mode=self.mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            compute_fn=lambda: self._compute_selected_indices(
                y=y,
                n_samples=n_samples,
                n_total=n_total,
                random_state=random_state,
            ),
        )

        if self.verbose:
            self.logdebug(
                f"Reducing dataset of {X.shape[0]} to {n_samples} ({n_samples / X.shape[0] * 100:.2f}%) instances using random selection"
            )

        return self._normalize_selection_result(selection_result, n_total)


class KMedoidsUnderSampler(UnderSampler):
    # NOTE: keep in mind the size of the distance matrix. Check it on de datasets/{benchmark_suite}.xlsx

    # Saving the distance matrix:
    #    - For the smallest datasets: 0.003s to compute
    #    - For har (10299x561): 1.04s to compute, 3.2s to save, 0.05s to load the first time (0.001s the rest of the times)
    #    - For nomao (34465x118): 10s to compute
    #    - For mnist_784 (70000x784): 48s to compute (and loading the distance matrix takes 1.8s the first time and less than 1 second afterwards). In any case, running KMedoids then takes about 5 min
    #      And if you do it for 6 sizes by 5 seeds: 48s * 6 * 5 = 1440s = 24 minutes just to compute the mnist_784 distance matrix for the 30 selections we do in total.

    @staticmethod
    def get_name(init="random", method="alternate", metric="euclidean", **kwargs):
        init_str = str(init)
        init_str = init_str[:1].upper() + init_str[1:]
        method_str = str(method)
        method_str = method_str[:1].upper() + method_str[1:]
        metric_str = metric[:1].upper() + metric[1:]
        return "KMedoidsUnderSampler" + init_str + method_str + metric_str

    @staticmethod
    def _kpp_init(D, n_clusters, random_state_, n_local_trials=None):
        """Initialize medoids using the k-medoids++ strategy.

        This function is copied from
        ``sklearn_extra.cluster.KMedoids._kpp_init`` (BSD-3-Clause). Keeping
        the small initialization routine here lets us support
        ``init="k-medoids++"`` without depending on the unmaintained
        ``scikit-learn-extra`` package, whose binary extensions are
        incompatible with NumPy 2.
        """
        n_samples, _ = D.shape
        centers = np.empty(n_clusters, dtype=int)

        if n_local_trials is None:
            n_local_trials = 2 + int(np.log(n_clusters))

        center_id = random_state_.randint(n_samples)
        centers[0] = center_id

        closest_dist_sq = D[centers[0], :] ** 2
        current_pot = closest_dist_sq.sum()

        for cluster_index in range(1, n_clusters):
            rand_vals = random_state_.random_sample(n_local_trials) * current_pot
            candidate_ids = np.searchsorted(np.cumulative_sum(closest_dist_sq, dtype=np.float64), rand_vals)

            distance_to_candidates = D[candidate_ids, :] ** 2

            best_candidate = None
            best_pot = None
            best_dist_sq = None
            for trial in range(n_local_trials):
                new_dist_sq = np.minimum(closest_dist_sq, distance_to_candidates[trial])
                new_pot = new_dist_sq.sum()

                if (best_candidate is None) or (new_pot < best_pot):
                    best_candidate = candidate_ids[trial]
                    best_pot = new_pot
                    best_dist_sq = new_dist_sq

            centers[cluster_index] = best_candidate
            current_pot = best_pot
            closest_dist_sq = best_dist_sq

        return centers

    def __init__(
        self,
        space_name=None,
        dataset=None,
        init="random",
        method="alternate",
        metric="euclidean",
        use_cache=True,
        save_distance_matrices=True,  # This saves computing time but may consume a lot of disk space, use with caution.
        **kwargs,
    ):
        super().__init__(
            space_name=space_name,
            dataset=dataset,
            init=init,
            method=method,
            metric=metric,
            use_cache=use_cache,
            **kwargs,
        )
        self.init = init
        self.method = method
        self.metric = metric
        self.save_distance_matrices = bool(save_distance_matrices)
        # Keep only the most recently used distance matrix. This avoids
        # repeatedly opening the same on-disk cache while preventing several
        # potentially very large matrices from accumulating in memory.
        self._last_distance_matrix_key = None
        self._last_distance_matrix = None
        self._last_distance_matrix_compute_time = None
        self._last_distance_matrix_source = None

    def _distance_matrix_cache_key(self, n_total):
        return (
            getattr(self.dataset, "dataset_split_name", None),
            self.space_name,
            str(self.metric),
            int(n_total),
        )

    def _distance_matrix_cache_file(self):
        if self.space_name is None or self.dataset is None:
            return None
        dataset_name = getattr(self.dataset, "dataset_split_name", "unknown_dataset")
        metric_name = str(self.metric).replace(os.sep, "_")
        metric_folder = metric_name[:1].upper() + metric_name[1:]
        benchmark = str(getattr(self.dataset, "suitename", "unknown_suitename"))
        return (
            ckpt_folder
            / "Undersampling"
            / self.space_name
            / "DistanceMatrices"
            / metric_folder
            / benchmark
            / f"{dataset_name}__{metric_name}.npy"
        )

    def _distance_matrix_metadata_file(self):
        cache_file = self._distance_matrix_cache_file()
        if cache_file is None:
            return None
        return cache_file.with_suffix(".metadata.json")

    def _load_cached_distance_matrix(self, n_total):
        if not self.use_cache or not self._cache_ready():
            return None

        cache_file = self._distance_matrix_cache_file()
        metadata_file = self._distance_matrix_metadata_file()
        if (
            cache_file is None
            or metadata_file is None
            or not cache_file.exists()
            or not metadata_file.exists()
        ):
            if cache_file is not None and cache_file.exists():
                self.logwarning(
                    "found a cached distance matrix without computation-time metadata at %s. "
                    "It will be recomputed so selection times remain comparable.",
                    cache_file,
                )
            return None

        start = perf_counter()
        try:
            # Load eagerly so all disk I/O is completed before the KMedoids
            # algorithm timer starts. A memory map would defer page reads to
            # fit() and incorrectly count part of the load as algorithm time.
            distance_matrix = np.load(cache_file)
            with open(metadata_file, "r", encoding="utf-8") as metadata_stream:
                metadata = json.load(metadata_stream)
            compute_time = float(metadata["compute_time_seconds"])
            if not np.isfinite(compute_time) or compute_time < 0:
                raise ValueError("compute_time_seconds must be a finite non-negative number")
            load_time = perf_counter() - start
        except Exception as exc:
            self.logwarning(
                "could not load cached distance matrix and timing metadata from %s. "
                "It will be recomputed. Error: %s",
                cache_file,
                exc,
            )
            return None

        expected_shape = (n_total, n_total)
        if distance_matrix.shape != expected_shape:
            self.logwarning(
                "cached distance matrix shape mismatch at %s (expected %s, got %s). It will be recomputed.",
                cache_file,
                expected_shape,
                distance_matrix.shape,
            )
            return None

        self.loginfo(
            "loaded cached %s distance matrix from %s in %.3fs (original computation time: %.3fs)",
            self.metric,
            cache_file,
            load_time,
            compute_time,
        )
        return distance_matrix, compute_time

    def _save_distance_matrix(self, distance_matrix, compute_time):
        if not self.use_cache or not self._cache_ready():
            return None, None
        if not self.save_distance_matrices:
            return None, None

        cache_file = self._distance_matrix_cache_file()
        if cache_file is None:
            return None, None

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_file.with_name(f"{cache_file.stem}.{os.getpid()}.tmp.npy")
        matrix_size_gib = distance_matrix.nbytes / (1024**3)
        if distance_matrix.nbytes > 1024**3:
            self.loginfo(
                "saving %.2f GiB %s distance matrix to %s",
                matrix_size_gib,
                self.metric,
                cache_file,
            )
        start = perf_counter()
        np.save(tmp_file, distance_matrix)
        tmp_file.replace(cache_file)

        metadata_file = self._distance_matrix_metadata_file()
        tmp_metadata_file = metadata_file.with_name(f"{metadata_file.stem}.{os.getpid()}.tmp.json")
        with open(tmp_metadata_file, "w", encoding="utf-8") as metadata_stream:
            json.dump(
                {"compute_time_seconds": float(compute_time)},
                metadata_stream,
                ensure_ascii=False,
            )
        tmp_metadata_file.replace(metadata_file)

        save_time = perf_counter() - start
        return cache_file, save_time

    def _get_or_compute_distance_matrix(self, X):
        # matrix needs 4·N² bytes
        from sklearn.metrics import pairwise_distances

        n_total = len(X)
        cache_key = self._distance_matrix_cache_key(n_total=n_total)
        if self._last_distance_matrix is not None and self._last_distance_matrix_key == cache_key:
            self._last_distance_matrix_source = "memory cache"
            self.loginfo(
                "reusing cached %s distance matrix in memory for %s instances "
                "(original computation time: %.3fs).",
                self.metric,
                n_total,
                self._last_distance_matrix_compute_time,
            )
            return self._last_distance_matrix

        cached_distance_matrix = self._load_cached_distance_matrix(n_total=n_total)
        if cached_distance_matrix is not None:
            distance_matrix, compute_time = cached_distance_matrix
            self._last_distance_matrix_key = cache_key
            self._last_distance_matrix = distance_matrix
            self._last_distance_matrix_compute_time = compute_time
            self._last_distance_matrix_source = "disk cache"
            return distance_matrix

        self.loginfo(
            "computing %s distance matrix for %s instances.",
            self.metric,
            n_total,
        )
        start = perf_counter()
        distance_matrix = pairwise_distances(X, metric=self.metric).astype(np.float32, copy=False)
        compute_time = perf_counter() - start

        cache_file, save_time = self._save_distance_matrix(distance_matrix, compute_time)
        if cache_file is not None:
            self.loginfo(
                "computed %s distance matrix in %.3fs and saved it to %s in %.3fs",
                self.metric,
                compute_time,
                cache_file,
                save_time,
            )
        else:
            self.loginfo(
                "computed %s distance matrix in %.3fs. Matrix was not saved "
                "(use_cache=%s, save_distance_matrices=%s).",
                self.metric,
                compute_time,
                self.use_cache,
                self.save_distance_matrices,
            )
        self._last_distance_matrix_key = cache_key
        self._last_distance_matrix = distance_matrix
        self._last_distance_matrix_compute_time = compute_time
        self._last_distance_matrix_source = "computed"
        return distance_matrix

    def _compute_kmedoids_indices(self, X, n_samples, random_state):
        """
        OJO: al parecer sklearn-extra usa el metodo por defecto "alternate", que es más rápido pero mucho más impreciso, se queda atascado en minimos locales facilmente
        FasterPAM es mucho más recomendado
        """

        if n_samples >= X.shape[0]:
            return np.arange(X.shape[0])

        features = self._as_feature_array(X)
        self.logdebug(
            f"Fitting KMedoids to select {n_samples} instances from {len(X)}. "
            f"Random state: {random_state}. Method: {self.method}. Metric: {self.metric}. "
            f"save_distance_matrices={self.save_distance_matrices}"
        )
        distance_matrix = self._get_or_compute_distance_matrix(features)
        import kmedoids

        algorithm_start = perf_counter()
        if self.init == "k-medoids++":
            from sklearn.utils import check_random_state

            initial_medoids = self._kpp_init(
                distance_matrix,
                n_samples,
                check_random_state(random_state),
            )
            # kmedoids accepts an array of initial medoid indices in the first
            # constructor argument, despite naming that parameter n_clusters.
            km = kmedoids.KMedoids(
                initial_medoids,
                method=self.method,
                init="random",
            )
        else:
            km = kmedoids.KMedoids(
                n_samples,
                method=self.method,
                init=self.init,
                random_state=random_state,
            )
        km.fit(distance_matrix)
        algorithm_time = perf_counter() - algorithm_start
        distance_matrix_compute_time = self._last_distance_matrix_compute_time
        selection_time = distance_matrix_compute_time + algorithm_time
        self.loginfo(
            "selection completed: algorithm=%.3fs + distance-matrix computation=%.3fs "
            "(%s; load time excluded) = reported selection time %.3fs "
            "(space=%s, n_samples=%s, seed=%s, init=%s, method=%s, metric=%s)",
            algorithm_time,
            distance_matrix_compute_time,
            self._last_distance_matrix_source,
            selection_time,
            self.space_name,
            n_samples,
            random_state,
            self.init,
            self.method,
            self.metric,
        )
        # return kmedoids.medoid_indices_

        # Diagnostic only: this does not modify selected indices, only logs duplicate signatures.
        medoid_indices = np.asarray(km.medoid_indices_, dtype=int)
        try:
            selected_repr = features[medoid_indices]
            selected_unique_repr, inverse, counts = np.unique(
                selected_repr, axis=0, return_inverse=True, return_counts=True
            )
            if selected_unique_repr.shape[0] < selected_repr.shape[0]:
                duplicated_mask = counts[inverse] > 1
                dup_positions = np.where(duplicated_mask)[0]
                dup_original_indices = medoid_indices[dup_positions]

                self.logwarning(
                    "selected %s medoids but only %s unique feature vectors in selection space "
                    "(space=%s, n_samples=%s, seed=%s, init=%s).",
                    selected_repr.shape[0],
                    selected_unique_repr.shape[0],
                    self.space_name,
                    n_samples,
                    random_state,
                    self.init,
                )
                self.logwarning(
                    "duplicate medoid positions=%s, original_indices=%s",
                    dup_positions.tolist(),
                    dup_original_indices.tolist(),
                )

                if dup_positions.size > 0:
                    # print how many examples in the dataset have the same signature as the first duplicated example
                    example_vec = selected_repr[int(dup_positions[0])]
                    example_matches = int(np.all(features == example_vec, axis=1).sum())
                    self.logwarning(
                        "example duplicated signature appears %s times in candidate pool.",
                        example_matches,
                    )
        except Exception as exc:
            self.logdebug("duplicate-medoid diagnostics failed: %s", exc)

        return SelectionResult(
            selected_indices=medoid_indices,
            selection_time=selection_time,
            loaded_from_cache=False,
        )

    def select_instances(self, X, y=None, n_samples=None, random_state=42):
        """
        Selects instances using KMedoids clustering.
        NOTE: this method does not ensure that at least one instance from each class is selected!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        LATER THE EVALUATOR ADDS DUMMY INSTANCES IF ANY CLASS IS MISSING FROM THE TRAINING SET!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        """
        X, y = self._validate_selection_inputs(X, y)
        n_total = len(X)
        mode = f"init:{self.init}|method:{self.method}|metric:{self.metric}"
        selection_result = self._get_or_compute_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            compute_fn=lambda: self._compute_kmedoids_indices(
                X=X,
                n_samples=n_samples,
                random_state=random_state,
            ),
        )

        if self.verbose:
            self.logdebug(
                f"Reducing dataset of {X.shape[0]} to {n_samples} ({n_samples / len(X) * 100:.2f}%) instances using KMedoids selection"
            )

        return self._normalize_selection_result(selection_result, n_total)


class KCenterGreedySampler(UnderSampler):
    # Also know as: G-Coreset or Farthest Point Sampling (FPS)

    @staticmethod
    def get_name(metric="euclidean", n_init=1, **kwargs):
        metric_str = str(metric)
        metric_str = metric_str[:1].upper() + metric_str[1:]
        name = "KCenterGreedySampler" + metric_str
        if int(n_init) > 1:
            name += f"MultiStart{int(n_init)}"
        return name

    def __init__(
        self,
        space_name=None,
        dataset=None,
        metric="euclidean",
        n_init=1,
        use_cache=True,
        **kwargs,
    ):
        super().__init__(
            space_name=space_name,
            dataset=dataset,
            metric=metric,
            n_init=n_init,
            use_cache=use_cache,
            **kwargs,
        )
        self.metric = metric
        self.n_init = int(n_init)
        if self.n_init < 1:
            raise ValueError("n_init must be at least 1 for KCenterGreedySampler")

    def _update_min_distances(self, features, min_distances, center_idx):
        from sklearn.metrics import pairwise_distances

        distances = pairwise_distances(
            features,
            features[[center_idx]],
            metric=self.metric,
        ).reshape(-1)
        distances = distances.astype(np.float32, copy=False)

        if min_distances is None:
            return distances

        return np.minimum(min_distances, distances)

    def _greedy_from_first(self, features, n_samples, first_idx):
        n_total = features.shape[0]
        selected_indxs = []
        min_distances = None
        for _ in range(n_samples):
            if selected_indxs:
                candidate_distances = min_distances.copy()
                candidate_distances[np.asarray(selected_indxs, dtype=int)] = -np.inf
                next_idx = int(np.argmax(candidate_distances))

                if not np.isfinite(candidate_distances[next_idx]):
                    remaining_indxs = np.setdiff1d(
                        np.arange(n_total),
                        np.asarray(selected_indxs, dtype=int),
                        assume_unique=False,
                    )
                    next_idx = int(remaining_indxs[0])
            else:
                next_idx = int(first_idx)

            selected_indxs.append(next_idx)
            min_distances = self._update_min_distances(
                features=features,
                min_distances=min_distances,
                center_idx=next_idx,
            )
        radius = float(np.max(min_distances)) if min_distances is not None else 0.0
        return np.asarray(selected_indxs, dtype=int), radius

    def _compute_kcenter_greedy_indices(self, X, n_samples, random_state):
        if n_samples is None:
            raise ValueError("n_samples must be provided for KCenterGreedySampler")
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0 for KCenterGreedySampler")
        if n_samples >= X.shape[0]:
            return np.arange(X.shape[0])

        features = self._as_feature_array(X)
        n_total = features.shape[0]
        rng = np.random.RandomState(random_state)
        first_idx = int(rng.choice(np.arange(n_total)))
        starts = [first_idx]
        if self.n_init > 1:
            remaining = np.delete(np.arange(n_total), first_idx)
            extra = rng.choice(
                remaining,
                size=min(self.n_init - 1, len(remaining)),
                replace=False,
            )
            starts.extend(int(index) for index in np.atleast_1d(extra))
        self.logdebug(
            f"Fitting KCenterGreedy to select {n_samples} instances from {n_total}. "
            f"Random state: {random_state}. Metric: {self.metric}. Starts: {len(starts)}."
        )

        candidates = [
            self._greedy_from_first(features, n_samples, candidate_start) for candidate_start in starts
        ]
        selected_indxs, best_radius = min(
            candidates,
            key=lambda candidate: (candidate[1], tuple(candidate[0].tolist())),
        )

        self.loginfo(
            "fit completed (space=%s, n_samples=%s, seed=%s, metric=%s, n_init=%s, max_min_distance=%.6f)",
            self.space_name,
            n_samples,
            random_state,
            self.metric,
            self.n_init,
            best_radius,
        )
        return selected_indxs

    def select_instances(self, X, y=None, n_samples=None, random_state=42):
        """
        Selects instances using k-center greedy selection.
        NOTE: this method does not ensure that at least one instance from each class is selected.
        """
        X, y = self._validate_selection_inputs(X, y)
        if n_samples is None:
            raise ValueError("n_samples must be provided for KCenterGreedySampler")
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0 for KCenterGreedySampler")

        n_total = X.shape[0]
        mode = f"metric:{self.metric}"
        if self.n_init > 1:
            mode += f"|n_init:{self.n_init}"
        selection_result = self._get_or_compute_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            compute_fn=lambda: self._compute_kcenter_greedy_indices(
                X=X,
                n_samples=n_samples,
                random_state=random_state,
            ),
        )

        if self.verbose:
            self.logdebug(
                f"Reducing dataset of {X.shape[0]} to {n_samples} ({n_samples / X.shape[0] * 100:.2f}%) instances using KCenterGreedy selection"
            )

        return self._normalize_selection_result(selection_result, n_total)


class MaxHerdingUnderSampler(UnderSampler):
    """MaxHerding selector adapted to the standard undersampler API."""

    @staticmethod
    def get_name(
        kernel="rbf",
        standardize=True,
        normalize=True,
        **kwargs,
    ):
        kernel_str = str(kernel)
        kernel_str = kernel_str[:1].upper() + kernel_str[1:]
        standardize_suffix = "Std" if bool(standardize) else "NoStd"
        normalize_suffix = "Norm" if bool(normalize) else "Raw"
        return f"MaxHerdingUnderSampler{kernel_str}{standardize_suffix}{normalize_suffix}"

    def __init__(
        self,
        space_name=None,
        dataset=None,
        kernel="rbf",
        batch_size=512,
        device=None,
        standardize=True,
        normalize=True,
        use_cache=True,
        **kwargs,
    ):
        super().__init__(
            space_name=space_name,
            dataset=dataset,
            kernel=kernel,
            standardize=standardize,
            normalize=normalize,
            use_cache=use_cache,
            **kwargs,
        )
        self.kernel = str(kernel)
        self.batch_size = int(batch_size)
        self.device = device
        self.standardize = bool(standardize)
        self.normalize = bool(normalize)

    def _resolve_device(self):
        import torch

        if self.device is not None:
            return str(self.device)
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _preprocess_features(self, X):
        """Prepare encoded features for MaxHerding's fixed-bandwidth kernel.

        Standardizing each encoded dimension prevents high-variance coordinates
        from dominating Euclidean distances. L2-normalizing each row then puts
        observations on a common scale, keeping the fixed ``h=1`` RBF kernel
        away from all-zero or all-one saturation. This is deliberately applied
        *after* the OriginalSpace or TabClustPFN encoder, so both raw-space
        features and learned embeddings receive the same selector-specific
        geometry used by the historical MaxHerding experiments.
        """
        features = self._as_feature_array(X)

        if self.standardize:
            from sklearn.preprocessing import StandardScaler

            features = (
                StandardScaler()
                .fit_transform(features)
                .astype(
                    np.float32,
                    copy=False,
                )
            )

        if self.normalize:
            row_norms = np.linalg.norm(features, axis=1, keepdims=True)
            epsilon = np.finfo(np.float32).eps
            features = features / np.maximum(row_norms, epsilon)

        return features.astype(np.float32, copy=False)

    def _compute_feature_kernel(self, features_t):
        import torch

        kernel_name = self.kernel.lower()
        if kernel_name == "linear":
            return torch.matmul(features_t, features_t.T)
        if kernel_name == "rbf":
            # Adapted from BorealisAI/uherding:
            # libs/uherding/deep-al/pycls/al/Sampling.py::RBFKernel.compute_kernel.
            # The original maxherding default uses h=1.0; this is intentionally
            # kept internal rather than exposed as a sampler parameter.
            distances = torch.cdist(features_t.unsqueeze(0), features_t.unsqueeze(0), p=2.0).squeeze(0)
            if distances.shape[0] == distances.shape[1]:
                distances[
                    torch.arange(distances.shape[0], device=distances.device),
                    torch.arange(distances.shape[0], device=distances.device),
                ] = 0.0
            return torch.exp(-1.0 * distances**2)
        if kernel_name == "tophat":
            distances = torch.cdist(features_t.unsqueeze(0), features_t.unsqueeze(0), p=2.0).squeeze(0)
            return distances < 1.0
        raise ValueError(f"Unknown MaxHerding kernel: {self.kernel}")

    def _compute_maxherding_indices(self, X, n_samples, random_state):
        if n_samples is None:
            raise ValueError("n_samples must be provided for MaxHerdingUnderSampler")
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0 for MaxHerdingUnderSampler")
        if n_samples >= len(X):
            return np.arange(len(X))

        import torch

        features = self._preprocess_features(X)
        device = self._resolve_device()

        torch.manual_seed(int(random_state))
        features_t = torch.from_numpy(features).to(device)

        # Adapted from BorealisAI/uherding:
        # libs/uherding/deep-al/pycls/al/Sampling.py::maxherding with
        # is_grad_embed=False. LUCoS does not have classifier probabilities in
        # the undersampler API, so this is the feature-coverage branch only.
        with torch.no_grad():
            kernel_all = self._compute_feature_kernel(features_t)
            selected = []
            selected_mask = torch.zeros(kernel_all.shape[0], dtype=torch.bool, device=device)
            max_embedding = torch.zeros(1, kernel_all.shape[1], dtype=kernel_all.dtype, device=device)

            for _ in range(int(n_samples)):
                updated_max_embedding = kernel_all - max_embedding
                updated_max_embedding[updated_max_embedding < 0] = 0

                scores = updated_max_embedding.mean(dim=-1)
                scores[selected_mask] = -torch.inf
                selected_index = int(torch.argmax(scores).item())

                selected.append(selected_index)
                selected_mask[selected_index] = True
                max_embedding = updated_max_embedding[selected_index].unsqueeze(0) + max_embedding

        selected_indxs = np.asarray(selected, dtype=int)

        self.loginfo(
            "fit completed (space=%s, n_samples=%s, seed=%s, kernel=%s, device=%s)",
            self.space_name,
            n_samples,
            random_state,
            self.kernel,
            device,
        )
        return selected_indxs

    def select_instances(
        self,
        X,
        y=None,
        n_samples=None,
        random_state=42,
    ):
        """
        Selects instances with MaxHerding feature coverage.
        """
        X, y = self._validate_selection_inputs(X, y)
        if n_samples is None:
            raise ValueError("n_samples must be provided for MaxHerdingUnderSampler")
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0 for MaxHerdingUnderSampler")

        n_total = len(X)
        mode = (
            f"kernel:{self.kernel}|batch:{self.batch_size}|"
            f"standardize:{self.standardize}|normalize:{self.normalize}"
        )
        selection_result = self._get_or_compute_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            compute_fn=lambda: self._compute_maxherding_indices(
                X=X,
                n_samples=n_samples,
                random_state=random_state,
            ),
        )

        if self.verbose:
            self.logdebug(
                f"Reducing dataset of {X.shape[0]} to {n_samples} ({n_samples / len(X) * 100:.2f}%) instances using MaxHerding selection"
            )

        return self._normalize_selection_result(selection_result, n_total)


class RDSSUnderSampler(UnderSampler):
    @staticmethod
    def get_name(**kwargs):

        return "RDSSUnderSampler"

    def __init__(self, space_name=None, dataset=None, use_cache=True, **kwargs):
        super().__init__(space_name=space_name, dataset=dataset, use_cache=use_cache, **kwargs)

    def _compute_rdss_indices(self, X, n_samples, alpha):
        raise NotImplementedError

    def select_instances(self, X, y=None, n_samples=None, alpha=None, random_state=42):
        """
        Selects instances using RDSS (Representative and Diverse Sample Selection).
        """
        X, y = self._validate_selection_inputs(X, y)
        n_total = len(X)
        if n_samples is None:
            raise ValueError("n_samples must be provided for RDSSUnderSampler")
        if n_samples <= 0:
            raise ValueError("n_samples must be > 0 for RDSSUnderSampler")

        if alpha is None:
            alpha = 1 - 1 / np.sqrt(max(1, int(n_samples)))
        mode = f"alpha:{float(alpha):.8f}"
        selection_result = self._get_or_compute_indices(
            mode=mode,
            n_samples=n_samples,
            random_state=random_state,
            n_total=n_total,
            compute_fn=lambda: self._compute_rdss_indices(
                X=X,
                n_samples=n_samples,
                alpha=float(alpha),
            ),
        )

        if self.verbose:
            self.logdebug(
                f"Reducing dataset of {X.shape[0]} to {n_samples} ({n_samples / len(X) * 100:.2f}%) instances using RDSS selection"
            )

        return self._normalize_selection_result(selection_result, n_total)


class ZCoreUnderSampler(UnderSampler):
    """
    Instance selector using ZCore (Zero-Shot Coreset Selection).

    Configure the feature preprocessing and the seeded context score.

    """

    @staticmethod
    def get_name(redund_nn, redund_exp, **kwargs):

        return "ZCoreUnderSampler"

    def __init__(
        self,
        space_name=None,
        dataset=None,
        use_cache=True,
        sample_dim=2,
        redund_nn=1000,
        redund_exp=4,  # A high value penalizes very close neighbors and avoids local duplicates.
        num_workers=16,  # Number of threads
        n_sample=1e6,  # how many total random iterations ZCore runs to build the scores. Larger => more stable but slower
        rand_init=True,
        **kwargs,
    ):
        from types import SimpleNamespace

        super().__init__(
            space_name=space_name,
            dataset=dataset,
            use_cache=use_cache,
            redund_nn=redund_nn,
            redund_exp=redund_exp,
            **kwargs,
        )
        self.sample_dim = int(sample_dim)
        self.redund_nn = int(redund_nn)
        self.redund_exp = int(redund_exp)
        self.num_workers = int(num_workers)
        self.rand_init = bool(rand_init)
        self.scores_checkpoint_file = (
            self.checkpoint_file.with_suffix(".npz") if self.checkpoint_file is not None else None
        )
        self.args = SimpleNamespace(
            trial=0,
            n_sample=n_sample,
            num_workers=self.num_workers,
            rand_init=self.rand_init,
            sample_dim=2,
            redund_nn=redund_nn,
            redund_exp=redund_exp,
            dataset=self.dataset.dataset_split_name,
        )

    def _preprocess_embeddings_for_zcore(self, embeddings, args):
        """Drop constant dimensions and adjust zcore args before scoring."""
        min_vals = np.min(embeddings, axis=0)
        max_vals = np.max(embeddings, axis=0)
        valid_dim_mask = max_vals > min_vals
        n_valid_dims = int(np.sum(valid_dim_mask))

        if n_valid_dims == 0:
            self.logwarning(
                f"All embedding dimensions are constant with selection_space={self.space_name}. "
                "Returning uniform ZCore scores."
            )
            return None, None

        filtered_embeddings = embeddings[:, valid_dim_mask]
        dropped_dims = embeddings.shape[1] - filtered_embeddings.shape[1]
        if dropped_dims > 0:
            self.loginfo(
                f"Dropped {dropped_dims} constant embedding dimensions with "
                f"selection_space={self.space_name}."
            )

        zcore_args = copy.copy(args)
        zcore_args.sample_dim = min(int(args.sample_dim), n_valid_dims)
        if zcore_args.sample_dim != int(args.sample_dim):
            self.loginfo(
                f"Adjusted ZCore sample_dim from {args.sample_dim} to "
                f"{zcore_args.sample_dim} with selection_space={self.space_name}."
            )
        return filtered_embeddings, zcore_args
