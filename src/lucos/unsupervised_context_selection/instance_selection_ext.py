"""Memory-efficient baselines and supervised SSMA replay for TabArena."""

from __future__ import annotations

import multiprocessing
from time import perf_counter

import numpy as np

from lucos.unsupervised_context_selection.instance_selection import (
    MaxHerdingUnderSampler,
    RDSSUnderSampler,
    UnderSampler,
    ZCoreUnderSampler,
)


# ----------------------------------------------------------------------------- RDSS


def _sq_dists_to(X, sq, idx):
    d = sq + sq[idx] - 2.0 * (X @ X[idx])
    np.maximum(d, 0.0, out=d)
    return d


def rdss_khsample_chunked(X, n, alpha, gamma=0.5, chunk=2048):
    """Exact equivalent of RDSS.khsample(X, gaussiankernel(gamma), n, alpha), O(N) memory per chunk."""
    X = np.asarray(X, dtype=np.float64)
    N = X.shape[0]
    sq = np.einsum("ij,ij->i", X, X)
    mu = np.empty(N)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        d = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)
        np.maximum(d, 0.0, out=d)
        K = np.exp(-gamma * d)
        # reference: mu = sum over rows of (K - diag(diag(K))) / N; K is symmetric
        mu[s:e] = (K.sum(axis=1) - K[np.arange(e - s), np.arange(s, e)]) / N
    F = np.zeros(N)
    alive = np.ones(N, dtype=bool)
    S = []
    for i in range(min(n, N)):
        obj = F - alpha * mu
        obj[~alive] = np.inf
        idx = int(np.argmin(obj))
        S.append(idx)
        alive[idx] = False
        k = np.exp(-gamma * _sq_dists_to(X, sq, idx))
        F = (1.0 - 1.0 / (i + 1)) * F + (1.0 / (i + 1)) * k
    return S


def median_pairwise_distance(X, max_rows=4000, seed=0):
    X = np.asarray(X, dtype=np.float64)
    if len(X) > max_rows:
        X = X[np.random.RandomState(seed).choice(len(X), max_rows, replace=False)]
    sq = np.einsum("ij,ij->i", X, X)
    d = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    iu = np.triu_indices(len(X), 1)
    m = float(np.median(np.sqrt(np.maximum(d[iu], 0.0))))
    return m if m > 0 else 1.0


class RDSSChunkedUnderSampler(RDSSUnderSampler):
    @staticmethod
    def get_name(bandwidth="fixed", **kwargs):
        return "RDSSUnderSamplerMedianBW" if str(bandwidth) == "median" else "RDSSUnderSamplerGamma05"

    def __init__(self, space_name=None, dataset=None, use_cache=True, bandwidth="fixed", **kwargs):
        if bandwidth not in ("fixed", "median"):
            raise ValueError(f"bandwidth must be 'fixed' or 'median', got {bandwidth!r}")
        super().__init__(
            space_name=space_name, dataset=dataset, use_cache=use_cache, bandwidth=bandwidth, **kwargs
        )
        self.bandwidth = bandwidth
        self._scale = None

    def _compute_rdss_indices(self, X, n_samples, alpha):
        if n_samples >= len(X):
            return np.arange(len(X))
        X_np = self._as_feature_array(X, dtype=np.float64)
        if self.bandwidth == "median":
            if self._scale is None:
                self._scale = median_pairwise_distance(X_np)
                self.loginfo("RDSS median bandwidth: median pairwise distance = %.6g", self._scale)
            X_np = X_np / self._scale
        return np.asarray(rdss_khsample_chunked(X_np, n_samples, alpha, gamma=0.5), dtype=int)


# ----------------------------------------------------------------------------- MaxHerding


class MaxHerdingLowMemUnderSampler(MaxHerdingUnderSampler):
    CHUNK = 2048

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._path = None
        self._path_key = None

    def _kernel_chunked(self, features_t):
        import torch

        if self.kernel.lower() != "rbf":
            return self._compute_feature_kernel(features_t)
        n = features_t.shape[0]
        K = torch.empty((n, n), dtype=features_t.dtype, device=features_t.device)
        for s in range(0, n, self.CHUNK):
            e = min(n, s + self.CHUNK)
            d = torch.cdist(features_t[s:e].unsqueeze(0), features_t.unsqueeze(0), p=2.0).squeeze(0)
            r = torch.arange(e - s, device=d.device)
            d[r, r + s] = 0.0
            K[s:e] = torch.exp(-1.0 * d**2)
        return K

    def _compute_maxherding_indices(self, X, n_samples, random_state):
        if n_samples is None or n_samples <= 0:
            raise ValueError("n_samples must be > 0 for MaxHerdingLowMemUnderSampler")
        if n_samples >= len(X):
            return np.arange(len(X))
        key = (len(X), float(np.asarray(X[:5], dtype=np.float64).sum()))
        if self._path is not None and self._path_key == key and len(self._path) >= n_samples:
            return np.asarray(self._path[:n_samples], dtype=int)
        import torch

        features = self._preprocess_features(X)
        torch.manual_seed(int(random_state))
        features_t = torch.from_numpy(features).to(self._resolve_device())
        with torch.no_grad():
            K = self._kernel_chunked(features_t)
            n = K.shape[0]
            m = torch.zeros(n, dtype=K.dtype, device=K.device)
            mask = torch.zeros(n, dtype=torch.bool, device=K.device)
            scores = torch.empty(n, dtype=K.dtype, device=K.device)
            path = []
            for _ in range(int(n_samples)):
                for s in range(0, n, self.CHUNK):
                    e = min(n, s + self.CHUNK)
                    u = K[s:e] - m
                    u[u < 0] = 0
                    scores[s:e] = u.mean(dim=-1)
                scores[mask] = -torch.inf
                i = int(torch.argmax(scores).item())
                path.append(i)
                mask[i] = True
                u = K[i] - m
                u[u < 0] = 0
                m = u + m
            del K
        self._path, self._path_key = path, key
        self.loginfo(
            "low-mem MaxHerding path computed (space=%s, n_samples=%s)", self.space_name, n_samples
        )
        return np.asarray(path, dtype=int)


# ----------------------------------------------------------------------------- ZCore

_ZC_EMB = None


def _zc_init(emb):
    global _ZC_EMB
    _ZC_EMB = emb


def _zc_sample_score(seed, sample_dim, redund_nn, redund_exp, info, n_sample):
    """Re-implementation of libs/zcore/core/coreset/zcore.py::sample_score with a private seeded RNG."""
    rng = np.random.RandomState(seed)
    emb = _ZC_EMB
    n, n_dim = info["n"], info["n_dim"]
    scores = np.zeros(n)
    k = min(redund_nn, n - 1)
    for _ in range(n_sample):
        dim = rng.choice(n_dim, sample_dim, replace=False)
        sample = rng.triangular(info["min"][dim], info["med"][dim], info["max"][dim])
        idx = int(np.argmin(np.abs(emb[:, dim] - sample).sum(axis=1)))
        scores[idx] += 1
        if k <= 0:
            continue
        nn_dist = np.abs(emb[:, dim] - emb[idx, dim]).sum(axis=1)
        # reference: nn = argsort(nn_dist)[1:], then nn[0] (zero branch) or nn[:redund_nn]. Fast path:
        # partial sort of the k+2 smallest. If a tie could change the result (a second zero distance,
        # or a tie at the k-th neighbour boundary) fall back to the reference's full argsort, so the
        # output is identical to the reference, tie order included.
        kk = min(k + 1, n - 1)
        part = np.argpartition(nn_dist, kk)[: kk + 1]
        part = part[np.argsort(nn_dist[part], kind="stable")]
        ds = nn_dist[part]
        if ds[1] == 0 or (len(part) > k + 1 and ds[k] == ds[k + 1]):
            nn = np.argsort(nn_dist)[1:]
        else:
            nn = part[1 : k + 1]
        if nn_dist[nn[0]] == 0:
            scores[nn[0]] -= 1
        else:
            nn = nn[:redund_nn]
            pen = 1.0 / (nn_dist[nn] ** redund_exp)
            pen /= pen.sum()
            scores[nn] -= pen
    return scores


def zcore_scores_seeded(
    emb,
    seed,
    n_sample=1_000_000,
    num_workers=16,
    sample_dim=2,
    redund_nn=1000,
    redund_exp=4,
    rand_init=True,
):
    emb = np.asarray(emb, dtype=np.float64)
    info = {
        "n": len(emb),
        "n_dim": emb.shape[1],
        "min": emb.min(0),
        "max": emb.max(0),
        "med": np.median(emb, axis=0),
    }
    per = int(n_sample / num_workers)
    seeds = [int(seed) * 1000 + w + 1 for w in range(num_workers)]
    ctx = multiprocessing.get_context(
        "fork" if "fork" in multiprocessing.get_all_start_methods() else "spawn"
    )
    with ctx.Pool(num_workers, initializer=_zc_init, initargs=(emb,)) as pool:
        parts = pool.starmap(
            _zc_sample_score, [(s, sample_dim, redund_nn, redund_exp, info, per) for s in seeds]
        )
    if rand_init:
        scores = np.random.RandomState(int(seed)).uniform(0, 1, info["n"])
        for p in parts:
            scores += p
    else:
        scores = np.sum(parts, axis=0)
    lo = scores.min()
    return ((scores - lo) / (scores.max() - lo + 1e-12)).astype(np.float32)


class ZCoreSeededUnderSampler(ZCoreUnderSampler):
    @staticmethod
    def get_name(redund_nn=1000, redund_exp=4, **kwargs):
        return "ZCoreSeededUnderSampler"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mem = {}

    def _seed_file(self, seed):
        if not self.use_cache or self.checkpoint_file is None:
            return None
        return self.checkpoint_file.with_name(f"{self.checkpoint_file.stem}_seed{int(seed)}.npz")

    def _scores_for_seed(self, X, seed):
        seed = 0 if seed is None else int(seed)
        if seed in self._mem:
            return self._mem[seed]
        f = self._seed_file(seed)
        if f is not None and f.exists():
            with np.load(f, allow_pickle=False) as z:
                s = np.asarray(z["scores"])
            self._mem[seed] = s
            return s
        emb, zargs = self._preprocess_embeddings_for_zcore(X, self.args)
        if emb is None:
            s = np.ones(len(X), dtype=np.float32)
        else:
            s = zcore_scores_seeded(
                emb,
                seed,
                n_sample=int(zargs.n_sample),
                num_workers=self.num_workers,
                sample_dim=int(zargs.sample_dim),
                redund_nn=self.redund_nn,
                redund_exp=self.redund_exp,
                rand_init=self.rand_init,
            )
        if f is not None:
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, scores=s)
            tmp.replace(f)
        self._mem[seed] = s
        return s

    def select_instances(self, X, y=None, n_samples=None, random_state=42):
        t0 = perf_counter()
        X, y = self._validate_selection_inputs(X, y)
        scores = self._scores_for_seed(X, random_state)
        sel = np.argsort(-scores, kind="stable")[:n_samples]
        return self._computed_selection_result(self._normalize_selected_indices(sel, len(X)), t0)


# ----------------------------------------------------------------------------- SSMA oracle (replay)
class SSMAOracleSampler(UnderSampler):
    """Replay the published training-row positions for repeat 0 and fold 0."""

    @staticmethod
    def get_name(**kwargs):
        return "SSMAOracleSampler"

    def __init__(self, space_name=None, dataset=None, indices_file=None, **kwargs):
        kwargs.pop("use_cache", None)
        super().__init__(space_name=space_name, dataset=dataset, use_cache=False, **kwargs)
        import json
        from pathlib import Path

        if indices_file is None:
            indices_file = Path(__file__).parents[1] / "SSMA" / "ssma_oracle_indices.json"
        self._sets = json.loads(Path(indices_file).read_text(encoding="utf-8"))

    def select_instances(self, X, y=None, n_samples=None, random_state=42):
        t0 = perf_counter()
        X, y = self._validate_selection_inputs(X, y)
        split = str(self.dataset.dataset_split_name)
        name = str(self.dataset.name)
        if split != f"{name}_rep0_fold0":
            raise ValueError(f"SSMA oracle subsets exist only for repeat 0 / fold 0, not {split}")
        if name not in self._sets:
            raise ValueError(f"No SSMA reference for {name}")
        by_budget = {
            int(multiplier) * self.dataset.num_classes: subset
            for multiplier, subset in self._sets[name].items()
        }
        if n_samples not in by_budget:
            raise ValueError(
                f"no SSMA oracle subset of size {n_samples} for {name} (have {sorted(by_budget)})"
            )
        sel = np.asarray(by_budget[n_samples], dtype=int)
        if len(sel) != n_samples or len(np.unique(sel)) != len(sel) or sel.min() < 0 or sel.max() >= len(X):
            raise ValueError(f"invalid or duplicate oracle positions for a training fold of {len(X)} rows")
        return self._computed_selection_result(self._normalize_selected_indices(sel, len(X)), t0)
