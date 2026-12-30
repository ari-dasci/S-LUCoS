"""Figure for Section 5.5 (complements Table 5): absolute AUC against the supervised ceiling, and per-dataset agreement.

(a)-(c) mean AUC at 1C-4C of Random, original-space K-Center and LUCoS for TabPFN-3, TabICL v2 and TabFM, with the
        full-training-set AUC of the same model (supervised ceiling, dashed) where it was run (not for TabFM).
(d)     per-dataset LUCoS - Random (mean over 1C-4C): TabPFN-3 on the x axis, TabICL v2 / TabFM on the y axis.
Aggregation as in paper_stats.py / cross_model.py (mean over seeds, then splits, per dataset; TabFM failed fits = AUC 0.5).
Writes artifacts/paper/figures/v2_cross_model.pdf and cross_ceiling.json.
    python fig_cross_model.py
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import paper_stats as S

from analysis_paths import SUMMARIES as HERE, DATA

MODELS = [
    ("TabPFN-3", "allmetrics_v3_final.csv.gz", "TabPFNv3", False),
    ("TabICL v2", "allmetrics_tabicl_final.csv.gz", "TabICLv2", False),
    ("TabFM", "allmetrics_tabfm_final.csv.gz", "TabFM", True),
]
B = [1, 2, 4]
SHOW = [
    ("Random", "Random", "#7f7f7f", "o"),
    ("Orig/KCenter", "K-Center (original)", "#4c78a8", "s"),
    (S.LUCOS, "LUCoS", "#d62728", "D"),
]


def load(path, ev, impute):
    d = pd.read_csv(DATA / path)
    d = d[(d.evaluator == ev) & (d.metric == "AUC")].copy()
    sp = d.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = d.instance_selection_algorithm.map(S.SHORT)
    d["method"] = np.where(al.isin(["Random", "All"]), al, sp + "/" + al)
    C = d[al != "All"].groupby("dataset_name")["n_selected_samples"].min()
    d["b"] = (d.n_selected_samples / d.dataset_name.map(C)).round().astype(int)
    d.loc[al == "All", "b"] = 0
    if impute:  # same rule as cross_model.py --impute-failed
        keys = [
            "dataset_name",
            "method",
            "b",
            "random_state",
        ]  # full design x every split (grid fix of Nov 2026)
        grid = (
            d[["dataset_name", "repeat", "fold"]]
            .drop_duplicates()
            .merge(d[["method", "b", "random_state"]].drop_duplicates(), how="cross")
        )
        d = grid.merge(d[keys + ["repeat", "fold", "value"]], on=keys + ["repeat", "fold"], how="left")
        d["value"] = d["value"].fillna(0.5)
    d["metric"] = "AUC"
    return S.dataset_level(d, "AUC")  # index (dataset, b), columns methods


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42})
    A, out = {}, {}
    for name, path, ev, imp in MODELS:
        A[name] = load(path, ev, imp)
        a = A[name]
        ceil = (
            float(a.xs(0, level=1)["All"].mean())
            if 0 in a.index.get_level_values(1) and "All" in a
            else None
        )
        out[name] = {
            "ceiling_auc": ceil,
            "n_datasets": int(a.index.get_level_values(0).nunique()),
            "auc": {m: {f"{b}C": float(a.xs(b, level=1)[m].mean()) for b in B} for m, *_ in SHOW},
        }
        if ceil:
            out[name]["share_of_ceiling_gap_closed"] = {
                f"{b}C": float(
                    (a.xs(b, level=1)[S.LUCOS].mean() - a.xs(b, level=1)["Random"].mean())
                    / (ceil - a.xs(b, level=1)["Random"].mean())
                )
                for b in B
            }
    delta = {
        n: pd.concat(
            [A[n].xs(b, level=1)[S.LUCOS] - A[n].xs(b, level=1)["Random"] for b in B], axis=1
        ).mean(1)
        for n in A
    }
    for n in ["TabICL v2", "TabFM"]:
        x, y = delta["TabPFN-3"].align(delta[n], join="inner")
        rho, p = spearmanr(x, y)
        out[n]["per_dataset_gain_vs_tabpfn3"] = {
            "spearman_rho": float(rho),
            "p": float(p),
            "n": int(len(x)),
            "same_sign": int(((x > 0) == (y > 0)).sum()),
        }

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.6))
    axes = axes.ravel()
    lo = min(out[n]["auc"]["Random"]["1C"] for n in out) - 0.02
    hi = max([out[n]["ceiling_auc"] or 0 for n in out]) + 0.02
    for ax, (name, *_) in zip(axes[:3], MODELS):
        for m, lab, col, mk in SHOW:
            ax.plot(
                range(3),
                [out[name]["auc"][m][f"{b}C"] for b in B],
                marker=mk,
                color=col,
                label=lab,
                lw=1.4,
                ms=4,
            )
        c = out[name]["ceiling_auc"]
        if c:
            ax.axhline(c, color="k", ls="--", lw=1)
            ax.text(2.05, c - 0.012, f"all labels: {c:.3f}", ha="right", va="top", fontsize=7.5)
        else:
            ax.text(1, hi - 0.03, "ceiling not run", ha="center", va="top", fontsize=7.5, color="#555555")
        ax.set_xticks(range(3))
        ax.set_xticklabels([f"{b}C" for b in B])
        ax.set_ylim(lo, hi)
        ttl = name + ("\n(unfinished: 15 of 30 splits)" if name == "TabFM" else "")
        ax.set_title(ttl, fontsize=9, color="#d62728" if name == "TabFM" else "k")
        ax.set_xlabel("Labeling budget")
    axes[0].set_ylabel("Mean AUC (38 datasets)")
    axes[2].set_ylabel("Mean AUC (38 datasets)")
    axes[0].legend(frameon=False, fontsize=7.5, loc="center left")
    ax = axes[3]
    for n, col, mk in [("TabICL v2", "#4c78a8", "o"), ("TabFM", "#f58518", "^")]:
        x, y = delta["TabPFN-3"].align(delta[n], join="inner")
        r = out[n]["per_dataset_gain_vs_tabpfn3"]["spearman_rho"]
        ax.scatter(x, y, s=14, color=col, marker=mk, alpha=0.8, label=f"{n} ($\\rho$ = {r:.2f})")
    v = np.concatenate([delta[n].values for n in delta])
    m_ = max(abs(v.min()), abs(v.max())) * 1.08
    ax.plot([-m_, m_], [-m_, m_], color="grey", lw=0.8)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlim(-m_, m_)
    ax.set_ylim(-m_, m_)
    ax.set_xlabel("LUCoS $-$ Random, TabPFN-3")
    ax.set_ylabel("LUCoS $-$ Random, other TFM")
    ax.set_title("Per-dataset gain (mean of 1C–4C)", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    for i, a in enumerate(axes):
        a.text(
            -0.02,
            1.02,
            f"({'abcd'[i]})",
            transform=a.transAxes,
            fontsize=9,
            fontweight="bold",
            ha="right",
            va="bottom",
        )
    fig.tight_layout()
    fig.savefig(S.FIG / "v2_cross_model.pdf")
    (HERE / "cross_ceiling.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
