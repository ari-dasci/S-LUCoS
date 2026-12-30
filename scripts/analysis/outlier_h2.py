"""Direct test of hypothesis H2 (Section 3.5): does farthest-first selection collect outliers in the original space,
and does the latent space of the PIN encoder avoid them?  (Nov 2026, after the co-author review.)

Run inside the LuCoS container on LifeWatch, one dataset split per call (stage `outlier` of run_stage.sh):
    python outlier_h2.py --dataset <name> --repeat r --fold f --out <dir>

For one split it rebuilds the original-space features exactly as the selection did (OriginalSpaceEncoder +
TabularDistancePreprocessor from sample.yaml), loads the cached latent embeddings and the cached
selections (indices into the training split), and scores every selected instance by its OUTLIERNESS in each space:
    score(x) = mean Euclidean distance to its k = 10 nearest neighbours in a fixed random reference sample of the pool
               (at most 5,000 instances; self-distance excluded),
    percentile(x) = share of reference instances with a lower score (0.5 = typical, close to 1 = extreme).
Output: <out>/<dataset>_r<r>f<f>.csv (one row per selection) and .json (per-split diagnostics of the two spaces).

Pre-registered predictions (stated before the results were seen, ENCARGO 2026-11-24):
  P1  LUCoS (K-Center, latent) selects instances with a lower original-space outlier percentile than K-Center in the
      original space, at 1C-4C (Wilcoxon over datasets). H2 is refuted if this fails.
  P2  Across datasets, the larger this reduction, the larger the AUC gain of LUCoS over original-space K-Center
      (Spearman < 0).
  P3  Within original-space K-Center, contexts with more extreme instances have lower AUC at equal class coverage.
  P4  Mechanism: the latent space compresses the extremes (ratio of the 99th to the 50th percentile of the score is
      smaller in the latent space than in the original space).
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd

from analysis_paths import ROOT

from lucos.utils.paths import ckpt_folder as CKPT

METHODS = [
    ("OriginalSpace", "RandomUnderSamplerUnsupervised"),
    ("OriginalSpace", "KCenterGreedySamplerEuclidean"),
    ("TabClustPFNSpace", "KCenterGreedySamplerEuclidean"),
    ("OriginalSpace", "KMedoidsUnderSamplerK-medoids++AlternateEuclidean"),
    ("TabClustPFNSpace", "KMedoidsUnderSamplerK-medoids++AlternateEuclidean"),
]
K_NN, N_REF, SEED = 10, 5000, 0


def knn_scores(X, query, ref, k=K_NN, chunk=2048):
    """Mean distance of X[query] to its k nearest neighbours in X[ref], excluding the instance itself."""
    R = X[ref].astype(np.float32)
    r2 = (R * R).sum(1)
    out = np.empty(len(query), dtype=np.float64)
    pos_in_ref = {int(j): t for t, j in enumerate(ref)}
    for s in range(0, len(query), chunk):
        q = query[s : s + chunk]
        Q = X[q].astype(np.float32)
        d2 = (Q * Q).sum(1)[:, None] + r2[None, :] - 2.0 * Q @ R.T
        np.maximum(d2, 0, out=d2)
        for t, j in enumerate(q):  # exclude self
            if int(j) in pos_in_ref:
                d2[t, pos_in_ref[int(j)]] = np.inf
        kk = min(k, R.shape[0] - 1)
        part = np.partition(d2, kk - 1, axis=1)[:, :kk]
        out[s : s + chunk] = np.sqrt(part).mean(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repeat", type=int, required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    from omegaconf import OmegaConf
    from lucos.utils.dataset import Benchmark
    from lucos.unsupervised_context_selection.experiment_utils import (
        prepare_dataset_split,
        instantiate_encoder,
        get_encoder_config,
        encode_train_space,
    )

    cfg = OmegaConf.load(ROOT / "config/sample.yaml")
    bcfg = OmegaConf.to_container(cfg.benchmark, resolve=True)
    bcfg["dataset_names"] = [a.dataset]
    bench = Benchmark(**bcfg)
    ds = [d for d in bench.get_datasets()][0]
    split = prepare_dataset_split(ds, a.repeat, a.fold, cfg.experiment)
    name = f"{ds.name}_rep{a.repeat}_fold{a.fold}"
    sp = [s for s in cfg.instance_selection if "OriginalSpace" in get_encoder_config(s).target][0]
    enc = instantiate_encoder(
        get_encoder_config(sp),
        device="cpu",
        dataset=ds,
        preprocessor_config=sp.get("instance_selection_preprocessor"),
    )
    Xo = np.asarray(encode_train_space(enc, split.x_train), dtype=np.float32)
    Z = np.load(CKPT / "encoders/TabClustPFNEncoder/tabarena-v0.1" / f"{name}.npy").astype(np.float32)
    y = np.asarray(split.y_train)
    N, C = len(y), int(ds.num_classes)
    assert Xo.shape[0] == N == Z.shape[0], (Xo.shape, Z.shape, N)

    rng = np.random.RandomState(SEED)
    ref = np.sort(rng.choice(N, size=min(N, N_REF), replace=False))
    sel = {}
    for space, alg in METHODS:
        f = CKPT / "Undersampling" / space / alg / "tabarena-v0.1" / f"{name}.json"
        cache = json.loads(f.read_text())
        for b in [1, 2, 4, 8]:
            for seed, idx in cache.get(str(b * C), {}).items():
                sel[(space, alg, b * C, int(seed))] = np.asarray(idx, dtype=int)
    allsel = np.unique(np.concatenate([v for v in sel.values()])) if sel else np.array([], int)
    query = np.unique(np.concatenate([ref, allsel]))
    stats, pct = {}, {}
    for tag, X in [("orig", Xo), ("lat", Z)]:
        s = knn_scores(X, query, ref)
        sref = np.sort(s[np.searchsorted(query, ref)])
        full = dict(zip(query.tolist(), s))
        pct[tag] = {
            j: float(np.searchsorted(sref, full[j], side="left") / len(sref)) for j in allsel.tolist()
        }
        stats[tag] = dict(
            q50=float(np.quantile(sref, 0.5)),
            q95=float(np.quantile(sref, 0.95)),
            q99=float(np.quantile(sref, 0.99)),
            ratio99_50=float(np.quantile(sref, 0.99) / max(np.quantile(sref, 0.5), 1e-12)),
        )
        if tag == "orig":
            s_orig_ref = s[np.searchsorted(query, ref)]
        else:
            s_lat_ref = s[np.searchsorted(query, ref)]
    from scipy.stats import spearmanr

    stats["spearman_orig_lat"] = float(spearmanr(s_orig_ref, s_lat_ref)[0])
    # where do the 5% most extreme original-space instances fall in the latent space?
    top = s_orig_ref >= np.quantile(s_orig_ref, 0.95)
    lat_rank = np.argsort(np.argsort(s_lat_ref)) / (len(s_lat_ref) - 1)
    stats["latent_pct_of_orig_top5"] = float(lat_rank[top].mean())
    stats.update(
        dataset=ds.name,
        repeat=a.repeat,
        fold=a.fold,
        n_train=N,
        n_classes=C,
        d_orig=int(Xo.shape[1]),
        n_ref=int(len(ref)),
        seconds=round(time.time() - t0, 1),
    )
    rows = []
    for (space, alg, n, seed), idx in sel.items():
        po = np.array([pct["orig"][j] for j in idx])
        pl = np.array([pct["lat"][j] for j in idx])
        rows.append(
            dict(
                dataset_name=ds.name,
                repeat=a.repeat,
                fold=a.fold,
                instance_selection_space=space,
                instance_selection_algorithm=alg,
                n_selected_samples=n,
                random_state=seed,
                pct_orig_mean=po.mean(),
                pct_orig_max=po.max(),
                top5_orig=(po >= 0.95).mean(),
                pct_lat_mean=pl.mean(),
                top5_lat=(pl >= 0.95).mean(),
                classes_covered=int(len(np.unique(y[idx]))),
            )
        )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"{ds.name}_r{a.repeat}f{a.fold}.csv", index=False)
    (out / f"{ds.name}_r{a.repeat}f{a.fold}.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
