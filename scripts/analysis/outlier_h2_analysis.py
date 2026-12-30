"""Analysis of the H2 outlier test (outlier_h2.py, stage `outlier`, LifeWatch Nov 2026).

    python outlier_h2_analysis.py   -> outlier_h2.json, outlier_h2.txt, artifacts/paper/tables/v2_outlier_table.tex

Inputs: outlier_h2_selections.csv.gz (one row per selection: original- and latent-space outlier percentiles of the
selected instances), outlier_h2_splits.csv.gz (per-split diagnostics of the two spaces), allmetrics_v3_final.csv.gz
(TabPFN-3 AUC of every selection) and selections_v3_final.csv.gz (logged class coverage, used to check that the
indices were aligned). Pre-registered predictions P1-P4: see outlier_h2.py. Dataset = unit of analysis (mean over
30 splits x 5 seeds); Wilcoxon signed-rank and Spearman over the 38 datasets, uncorrected.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

from analysis_paths import SUMMARIES as HERE, DATA, PAPER

import paper_stats as S

TABLE = PAPER / "tables" / "v2_outlier_table.tex"
K = [
    "dataset_name",
    "repeat",
    "fold",
    "instance_selection_space",
    "instance_selection_algorithm",
    "n_selected_samples",
    "random_state",
]
BUD = [1, 2, 4, 8]
SHOW = ["Random", "Orig/KMed", "Latent/KMed", "Orig/KCenter", S.LUCOS]


def label(df):
    sp = df.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = df.instance_selection_algorithm.map(S.SHORT)
    return pd.Series(np.where(al.isin(["Random", "All"]), al, sp + "/" + al), index=df.index)


def wil(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(wilcoxon(x).pvalue) if (x != 0).sum() > 5 else float("nan")


def main():
    out, txt = {}, []

    def P(*a):
        return txt.append(" ".join(str(x) for x in a))

    o = pd.read_csv(DATA / "outlier_h2_selections.csv.gz")
    sp = pd.read_csv(DATA / "outlier_h2_splits.csv.gz")
    o["method"] = label(o)
    C = sp.groupby("dataset").n_classes.first()
    o["ncls"] = o.dataset_name.map(C)
    o["b"] = (o.n_selected_samples / o.ncls).round().astype(int)
    out["n_selections"] = int(len(o))
    out["n_splits"] = int(len(sp))
    out["n_datasets"] = int(o.dataset_name.nunique())
    P(f"selections {len(o)}, splits {len(sp)}, datasets {o.dataset_name.nunique()}")

    # alignment check: class coverage recomputed from the indices == coverage logged by the main run
    sel = pd.read_csv(DATA / "selections_v3_final.csv.gz")
    j = o.merge(sel[K + ["UCD"]], on=K, how="left")
    agree = float(((j.UCD * j.ncls).round() == j.classes_covered).mean())
    out["alignment_coverage_agreement"] = agree
    P(f"alignment: recomputed class coverage equals the logged one for {agree:.4%} of selections")

    # per dataset and budget
    g = o.groupby(["dataset_name", "b", "method"])[
        ["pct_orig_mean", "top5_orig", "pct_lat_mean", "top5_lat"]
    ].mean()
    tab = g.groupby(["b", "method"]).mean()
    out["means"] = {
        f"{m}|{b}": {k: float(tab.loc[(b, m), k]) for k in tab.columns} for b in BUD for m in SHOW
    }
    P(
        "\nmean over datasets: original-space outlier percentile / share in the original top 5% / latent percentile"
    )
    for m in SHOW:
        P(
            f"  {m:15s} "
            + " | ".join(
                f"{b}C {tab.loc[(b, m), 'pct_orig_mean']:.3f} {tab.loc[(b, m), 'top5_orig']:.3f} {tab.loc[(b, m), 'pct_lat_mean']:.3f}"
                for b in BUD
            )
        )

    # P1: LUCoS selects less extreme instances (original space) than original-space K-Center
    met = pd.read_csv(DATA / "allmetrics_v3_final.csv.gz")
    met = met[(met.evaluator == "TabPFNv3") & (met.metric == "AUC")]
    a = o.merge(met[K + ["value"]], on=K, how="inner")
    out["n_joined_auc"] = int(len(a))
    A = a.groupby(["dataset_name", "b", "method"]).value.mean()
    full = a[a.classes_covered == a.ncls]
    Af = full.groupby(["dataset_name", "b", "method"]).value.mean()
    p1, p2, p3 = {}, {}, {}
    P("\nP1 LUCoS - Orig/KCenter, original-space outlier percentile (and share in the top 5%)")
    for b in BUD:
        x = g.xs(b, level="b")
        d = x.xs(S.LUCOS, level="method") - x.xs("Orig/KCenter", level="method")
        p1[b] = dict(
            dpct=float(d.pct_orig_mean.mean()),
            dpct_p=wil(d.pct_orig_mean),
            lower_on=int((d.pct_orig_mean < 0).sum()),
            dtop5=float(d.top5_orig.mean()),
            dtop5_p=wil(d.top5_orig),
            n=int(len(d)),
            okc=float(x.xs("Orig/KCenter", level="method").pct_orig_mean.mean()),
            lucos=float(x.xs(S.LUCOS, level="method").pct_orig_mean.mean()),
        )
        P(
            f"  {b}C: {p1[b]['okc']:.3f} -> {p1[b]['lucos']:.3f} (diff {p1[b]['dpct']:+.3f}, p={p1[b]['dpct_p']:.2g}, lower on "
            f"{p1[b]['lower_on']}/{p1[b]['n']}) | top-5% share diff {p1[b]['dtop5']:+.3f} (p={p1[b]['dtop5_p']:.2g})"
        )
        # P2: across datasets, reduction in outlierness vs AUC gain (overall and among contexts with every class)
        da = A.xs(b, level="b").xs(S.LUCOS, level="method") - A.xs(b, level="b").xs(
            "Orig/KCenter", level="method"
        )
        daf = Af.xs(b, level="b").unstack("method")
        daf = (
            (daf[S.LUCOS] - daf["Orig/KCenter"]).dropna()
            if {S.LUCOS, "Orig/KCenter"} <= set(daf.columns)
            else pd.Series(dtype=float)
        )
        r, pr = spearmanr(d.pct_orig_mean.reindex(da.index), da)
        common = daf.index.intersection(d.index)
        rf, prf = (
            spearmanr(d.pct_orig_mean.reindex(common), daf.reindex(common))
            if len(common) > 5
            else (np.nan, np.nan)
        )
        p2[b] = dict(
            rho=float(r),
            p=float(pr),
            rho_covered=float(rf),
            p_covered=float(prf),
            n_covered=int(len(common)),
        )
        # P3: within Orig/KCenter, contexts with more extreme instances have lower AUC at equal (full) coverage
        rows = []
        for ds, x3 in full[(full.b == b) & (full.method == "Orig/KCenter")].groupby("dataset_name"):
            if len(x3) >= 10 and x3.pct_orig_mean.nunique() > 2 and x3.value.nunique() > 2:
                rows.append(spearmanr(x3.pct_orig_mean, x3.value)[0])
        rows = np.array(rows, float)
        rows = rows[~np.isnan(rows)]
        p3[b] = dict(
            mean_rho=float(rows.mean()) if len(rows) else float("nan"),
            p=wil(rows),
            n=int(len(rows)),
            negative=int((rows < 0).sum()),
        )
    P(
        "\nP2 Spearman over datasets: (LUCoS - Orig/KC) outlier percentile vs (LUCoS - Orig/KC) AUC  [all contexts | contexts with every class]"
    )
    for b in BUD:
        v = p2[b]
        P(
            f"  {b}C rho {v['rho']:+.2f} (p={v['p']:.2g}) | covered rho {v['rho_covered']:+.2f} (p={v['p_covered']:.2g}, n={v['n_covered']})"
        )
    P("\nP3 within Orig/KCenter, contexts with every class: per-dataset Spearman(outlier percentile, AUC)")
    for b in BUD:
        v = p3[b]
        P(
            f"  {b}C mean rho {v['mean_rho']:+.3f} (p={v['p']:.2g}, negative on {v['negative']}/{v['n']} datasets)"
        )
    out.update(P1=p1, P2=p2, P3=p3)

    # P4: mechanism, compression of the extremes in the latent space (per dataset medians over splits)
    q = sp.groupby("dataset")[
        ["orig_ratio99_50", "lat_ratio99_50", "spearman_orig_lat", "latent_pct_of_orig_top5"]
    ].median()
    p4 = dict(
        orig_ratio=float(q.orig_ratio99_50.median()),
        lat_ratio=float(q.lat_ratio99_50.median()),
        lower_in_latent=int((q.lat_ratio99_50 < q.orig_ratio99_50).sum()),
        n=int(len(q)),
        p=wil(q.lat_ratio99_50 - q.orig_ratio99_50),
        spearman_orig_lat=float(q.spearman_orig_lat.median()),
        latent_pct_of_orig_top5=float(q.latent_pct_of_orig_top5.median()),
    )
    out["P4"] = p4
    P(
        f"\nP4 ratio of the 99th to the 50th percentile of the outlier score (median over datasets): original {p4['orig_ratio']:.2f}, "
        f"latent {p4['lat_ratio']:.2f}; smaller in the latent space on {p4['lower_in_latent']}/{p4['n']} datasets (p={p4['p']:.2g}). "
        f"Spearman original vs latent score {p4['spearman_orig_lat']:.2f}; the 5% most extreme original instances sit at the "
        f"{p4['latent_pct_of_orig_top5']:.2f} percentile in the latent space."
    )
    (HERE / "outlier_h2.json").write_text(json.dumps(out, indent=1))
    (HERE / "outlier_h2.txt").write_text("\n".join(txt))
    print("\n".join(txt))
    table(out)


def table(o):
    mm, p1 = o["means"], o["P1"]
    name = {
        "Random": "Random",
        "Orig/KMed": "$K$-Medoids, original space",
        "Latent/KMed": "$K$-Medoids, latent space",
        "Orig/KCenter": "$K$-Center, original space",
        S.LUCOS: "LUCoS",
    }
    L = [
        r"\begin{table}[!tbp]",
        r"\centering",
        r"\footnotesize",
        r"\caption{\newr{Outlier test of hypothesis H2 (38 datasets, 30 splits, five seeds). Outlierness of an instance: mean "
        r"Euclidean distance to its ten nearest neighbors in the standardized original space, expressed as a percentile of "
        r"the training pool (0.5 is typical, 1 the most extreme). Top: mean percentile of the selected instances and share of "
        r"them among the 5\% most extreme instances of the pool. Bottom: LUCoS minus $K$-Center in the original space; bold: "
        r"Wilcoxon $p < 0.05$ over the 38 datasets, uncorrected.}}",
        r"\label{tab:outliers}",
        r"\newr{\begin{tabular}{lcccc}",
        r"\toprule",
        r" & 1C & 2C & 4C & 8C \\",
        r"\midrule",
        r"\multicolumn{5}{l}{\textit{Mean outlier percentile of the selected instances}} \\",
    ]
    for m in SHOW:
        L.append(
            f"\\quad {name[m]} & "
            + " & ".join(f"{mm[f'{m}|{b}']['pct_orig_mean']:.2f}" for b in BUD)
            + r" \\"
        )
    L.append(r"\multicolumn{5}{l}{\textit{Share of the selected instances among the 5\% most extreme}} \\")
    for m in SHOW:
        L.append(
            f"\\quad {name[m]} & " + " & ".join(f"{mm[f'{m}|{b}']['top5_orig']:.2f}" for b in BUD) + r" \\"
        )

    def sg(v, p):
        return f"$\\mathbf{{{v:+.3f}}}$" if p < 0.05 else f"${v:+.3f}$"

    L += [
        r"\midrule",
        r"\quad LUCoS $-$ $K$-Center (original), percentile & "
        + " & ".join(
            sg(
                p1[str(b)]["dpct"] if str(b) in p1 else p1[b]["dpct"],
                p1[str(b)]["dpct_p"] if str(b) in p1 else p1[b]["dpct_p"],
            )
            for b in BUD
        )
        + r" \\",
        r"\quad LUCoS $-$ $K$-Center (original), top-5\% share & "
        + " & ".join(
            sg(
                p1[str(b)]["dtop5"] if str(b) in p1 else p1[b]["dtop5"],
                p1[str(b)]["dtop5_p"] if str(b) in p1 else p1[b]["dtop5_p"],
            )
            for b in BUD
        )
        + r" \\",
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    TABLE.write_text(
        "% generated by scripts/analysis/outlier_h2_analysis.py\n" + "\n".join(L) + "\n", encoding="utf-8"
    )
    print("table written:", TABLE)


if __name__ == "__main__":
    main()
