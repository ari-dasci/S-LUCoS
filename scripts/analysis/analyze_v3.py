"""Analysis of the LifeWatch TabArena re-run (exp ids tabarena_v3 / tabarena_v25recon).

usage:
  python analyze_v3.py collect <raw_root> <out.csv.gz>    # on the server (inside the image): AUC rows only
  python analyze_v3.py report  <auc.csv.gz> [--oroel-agg <results_tabarena_LUCoS_agg.csv>]

Unit of analysis = dataset (38). Per dataset x method x budget: mean over seeds within a split, then over
splits. Paired comparisons are over datasets: mean difference, bootstrap 95% CI (10k resamples), W/L,
Wilcoxon signed-rank. Noise floor printed first: median across datasets of the split-to-split SD of
Random's AUC, and the paired SE of a method-vs-method mean difference.
"""

from __future__ import annotations
import argparse
import glob
from pathlib import Path
import numpy as np
import pandas as pd

SHORT = {
    "RandomUnderSamplerUnsupervised": "Random",
    "KMedoidsUnderSamplerBuildFasterpamEuclidean": "KMed-build",
    "KMedoidsUnderSamplerK-medoids++AlternateEuclidean": "KMed++",
    "KCenterGreedySamplerEuclidean": "KCenter",
    "MaxHerdingUnderSamplerRbfStdNorm": "MaxHerding",
    "RDSSUnderSamplerGamma05": "RDSS(g=0.5)",
    "RDSSUnderSamplerMedianBW": "RDSS(median)",
    "ZCoreSeededUnderSampler": "ZCore",
    "All": "All",
}
SPACE = {"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent", "TabClustPFN": "Latent"}


def collect(root, out):
    files = glob.glob(str(Path(root) / "**" / "raw" / "evaluations" / "*.csv"), recursive=True)
    parts = []
    for f in files:
        d = pd.read_csv(f)
        d = d[d["metric"] == "AUC"]
        d["exp"] = Path(f).parts[-5] if "lucos_" in f else ""
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"{len(files)} files, {len(df)} AUC rows -> {out}")


def boot_ci(x, B=10000, seed=0):
    r = np.random.RandomState(seed)
    s = r.choice(x, (B, len(x))).mean(1)
    return np.percentile(s, [2.5, 97.5])


def tidy(df):
    df = df.copy()
    df["space"] = df["instance_selection_space"].map(lambda s: SPACE.get(s, s))
    df["algo"] = df["instance_selection_algorithm"].map(lambda s: SHORT.get(s, s))
    df["method"] = df["space"] + "/" + df["algo"]
    # C = smallest non-All context size per dataset (budget 1C)
    C = df[df.algo != "All"].groupby("dataset_name")["n_selected_samples"].min()
    df["b"] = (df["n_selected_samples"] / df["dataset_name"].map(C)).round().astype(int)
    df.loc[df.algo == "All", "b"] = 0
    return df


def per_dataset(df):
    s = df.groupby(["evaluator", "dataset_name", "method", "b", "repeat", "fold"])["value"].mean()
    split = s.rename("auc").reset_index()
    ds = (
        split.groupby(["evaluator", "dataset_name", "method", "b"])["auc"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    return split, ds


def paired(ds, ev, b, a, ref):
    w = ds[(ds.evaluator == ev) & (ds.b == b)].pivot(index="dataset_name", columns="method", values="mean")
    if a not in w or ref not in w:
        return None
    e = (w[a] - w[ref]).dropna().values
    if len(e) < 5:
        return None
    from scipy.stats import wilcoxon

    try:
        p = wilcoxon(e).pvalue
    except Exception:
        p = np.nan
    lo, hi = boot_ci(e)
    return dict(n=len(e), mean=e.mean(), lo=lo, hi=hi, w=int((e > 0).sum()), l=int((e < 0).sum()), p=p)


def report(path, oroel_agg=None):
    df = tidy(pd.read_csv(path))
    split, ds = per_dataset(df)
    for ev in sorted(ds.evaluator.unique()):
        d = ds[ds.evaluator == ev]
        nds = d.dataset_name.nunique()
        nsp = (
            split[split.evaluator == ev]
            .groupby("dataset_name")[["repeat", "fold"]]
            .apply(lambda x: len(x.drop_duplicates()))
            .median()
        )
        print("=" * 110)
        print(f"{ev}: {nds} datasets, median {nsp:.0f} splits per dataset")
        rnd = d[d.method == "Orig/Random"]
        if len(rnd):
            print(
                f"noise floor: median split-to-split SD of Random AUC = {rnd['std'].median():.4f} "
                f"(per budget: "
                + ", ".join(f"{b}C {g['std'].median():.3f}" for b, g in rnd.groupby("b"))
                + ")"
            )
        tab = d[d.b > 0].pivot_table(index="method", columns="b", values="mean", aggfunc="mean")
        cnt = d[d.b > 0].pivot_table(index="method", columns="b", values="mean", aggfunc="count")
        rank = d[d.b > 0].copy()
        rank["rk"] = rank.groupby(["dataset_name", "b"])["mean"].rank(ascending=False)
        rk = rank.pivot_table(index="method", columns="b", values="rk", aggfunc="mean")
        print("\nmean AUC over datasets (n datasets in brackets if < all):")
        for m in tab.index:
            cells = []
            for b in tab.columns:
                v, n = tab.loc[m, b], cnt.loc[m, b]
                cells.append(f"{v:.4f}" + ("" if n == nds else f"[{int(n)}]"))
            print(f"  {m:22s} " + "  ".join(cells))
        print("\nmean rank (1 = best):")
        for m in rk.index:
            print(f"  {m:22s} " + "  ".join(f"{rk.loc[m, b]:6.2f}" for b in rk.columns))
        if (d.b == 0).any():
            print(f"\n  full-train reference (All): {d[d.b == 0]['mean'].mean():.4f}")
        for ref in ["Orig/Random", "Orig/KMed-build"]:
            print(f"\npaired vs {ref} (mean diff, 95% bootstrap CI over datasets, W/L, Wilcoxon p):")
            for m in sorted(tab.index):
                if m == ref:
                    continue
                line = []
                for b in tab.columns:
                    r = paired(ds, ev, b, m, ref)
                    line.append(
                        "      n/a        "
                        if r is None
                        else f"{r['mean']:+.4f}[{r['lo']:+.3f},{r['hi']:+.3f}] {r['w']}/{r['l']} p={r['p']:.3f}"
                    )
                print(f"  {m:22s} " + " | ".join(f"{b}C {x}" for b, x in zip(tab.columns, line)))
    if oroel_agg and "TabPFNv2_5" in set(ds.evaluator):
        reconcile(ds, oroel_agg)


def reconcile(ds, agg_path):
    agg = pd.read_csv(agg_path).set_index("dataset_name")
    print("=" * 110)
    print("RECONCILIATION with Oroel's archived TabArena aggregate (TabPFNv2_5, AUC mean):")
    col = {
        "Orig/Random": "OriginalSpace_RandomUnderSamplerUnsupervised",
        "Orig/KCenter": "OriginalSpace_KCenterGreedySamplerEuclidean",
        "Latent/KCenter": "TabClustPFNSpace_KCenterGreedySamplerEuclidean",
        "Orig/KMed-build": "OriginalSpace_KMedoidsUnderSamplerBuildFasterpamEuclidean",
        "Latent/KMed-build": "TabClustPFNSpace_KMedoidsUnderSamplerBuildFasterpamEuclidean",
    }
    d = ds[ds.evaluator == "TabPFNv2_5"]
    for b in sorted(d.b.unique()):
        if b == 0:
            continue
        w = d[d.b == b].pivot(index="dataset_name", columns="method", values="mean")
        print(f"\n--- {b}C")
        for m, c in col.items():
            cc = f"{b}C_{c}_TabPFNv2_5_AUC_mean"
            if m not in w or cc not in agg:
                continue
            j = w[[m]].join(agg[[cc]], how="inner").dropna()
            print(
                f"  {m:18s} ours {j[m].mean():.4f}  Oroel {j[cc].mean():.4f}  diff {(j[m] - j[cc]).mean():+.4f} "
                f"(n={len(j)}, per-dataset |diff| median {np.median(np.abs(j[m] - j[cc])):.4f})"
            )
        for m in ["Latent/KCenter", "Orig/KCenter", "Latent/KMed-build", "Orig/KMed-build"]:
            c, cr = col[m], col["Orig/Random"]
            a1, a0 = f"{b}C_{c}_TabPFNv2_5_AUC_mean", f"{b}C_{cr}_TabPFNv2_5_AUC_mean"
            if m in w and "Orig/Random" in w and a1 in agg and a0 in agg:
                ours = (w[m] - w["Orig/Random"]).dropna()
                theirs = (agg[a1] - agg[a0]).reindex(ours.index).dropna()
                lo, hi = boot_ci(ours.values)
                print(
                    f"  {m:18s} - Random: ours {ours.mean():+.4f} [{lo:+.3f},{hi:+.3f}]  Oroel {theirs.mean():+.4f}"
                )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "report"])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--oroel-agg", default=None)
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a.paths[0], a.paths[1])
    else:
        report(a.paths[0], a.oroel_agg)
