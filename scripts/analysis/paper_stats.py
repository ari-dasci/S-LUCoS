"""All numbers and figures for LUCoS v2 (arXiv revision), from the LifeWatch TabArena re-run (exp tabarena_v3).

Input : allmetrics_v3_final.csv.gz  (38 TabArena-v0.1 classification datasets x 10 repeats x 3 folds, TabPFN-3)
Output: paper_stats.json, paper_stats.txt, figures v2 into ../../artifacts/paper/figures/
Unit of analysis = dataset: mean over seeds within a split, then over the 30 splits.
LUCoS (v2) = K-Center greedy in the TabClustPFN PIN-encoder space.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, friedmanchisquare, mannwhitneyu, spearmanr, studentized_range

from analysis_paths import SUMMARIES as HERE, DATA, PAPER

FIG = PAPER / "figures"
SHORT = {
    "RandomUnderSamplerUnsupervised": "Random",
    "KMedoidsUnderSamplerK-medoids++AlternateEuclidean": "KMed",
    "KMedoidsUnderSamplerBuildFasterpamEuclidean": "KMedBuild",
    "KCenterGreedySamplerEuclidean": "KCenter",
    "MaxHerdingUnderSamplerRbfStdNorm": "MaxHerding",
    "RDSSUnderSamplerGamma05": "RDSS",
    "RDSSUnderSamplerMedianBW": "RDSSmed",
    "ZCoreSeededUnderSampler": "ZCore",
    "All": "All",
}
SEL = ["KMed", "KCenter", "MaxHerding", "RDSS", "RDSSmed", "ZCore"]
MAIN = ["Random"] + [f"Orig/{s}" for s in SEL] + [f"Latent/{s}" for s in SEL]
LUCOS = "Latent/KCenter"
BUDGETS = [1, 2, 4, 8, 16, 32]


def load():
    d = pd.read_csv(DATA / "allmetrics_v3_final.csv.gz")
    d = d[d.evaluator == "TabPFNv3"].copy()
    sp = d.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = d.instance_selection_algorithm.map(SHORT)
    d["method"] = np.where(al.isin(["Random", "All"]), al, sp + "/" + al)
    C = d[~al.isin(["All"])].groupby("dataset_name")["n_selected_samples"].min()
    d["b"] = (d.n_selected_samples / d.dataset_name.map(C)).round().astype(int)
    d.loc[al == "All", "b"] = 0
    return d


def dataset_level(d, metric):
    x = d[d.metric == metric]
    s = x.groupby(["dataset_name", "method", "b", "repeat", "fold"])["value"].mean().reset_index()
    return s.groupby(["dataset_name", "method", "b"])["value"].mean().unstack("method")  # index (ds, b)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def boot(x, B=10000, seed=0):
    r = np.random.RandomState(seed)
    s = r.choice(x, (B, len(x))).mean(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def ranks(w):
    return w.rank(axis=1, ascending=False).mean()


def main():
    d = load()
    out, txt = {}, []

    def P(*a):
        return txt.append(" ".join(str(x) for x in a))

    W = {m: dataset_level(d, m) for m in ["AUC", "ACC", "F1", "BalACC"]}
    A = W["AUC"]
    nds = A.index.get_level_values(0).nunique()
    out["n_datasets"] = int(nds)
    out["all_ref_auc"] = float(A.xs(0, level=1)["All"].mean())
    P("datasets", nds, "full-train TabPFN-3 AUC", round(out["all_ref_auc"], 4))
    # noise: seed-to-seed SD of Random within a split, and split-to-split SD of the seed-mean
    x = d[(d.metric == "AUC") & (d.method == "Random")]
    seed_sd = x.groupby(["dataset_name", "b", "repeat", "fold"])["value"].std().groupby("b").median()
    split_sd = (
        x.groupby(["dataset_name", "b", "repeat", "fold"])["value"]
        .mean()
        .groupby(["dataset_name", "b"])
        .std()
        .groupby("b")
        .median()
    )
    out["random_seed_sd"] = {int(b): float(v) for b, v in seed_sd.items()}
    out["random_split_sd"] = {int(b): float(v) for b, v in split_sd.items()}
    P(
        "Random AUC SD across seeds within split (median):",
        {b: round(v, 3) for b, v in out["random_seed_sd"].items()},
    )
    P("Random AUC SD across splits (median):", {b: round(v, 3) for b, v in out["random_split_sd"].items()})
    k = len(MAIN)
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * nds))
    out["nemenyi_cd"] = float(cd)
    tab = {}
    for b in BUDGETS:
        w = A.xs(b, level=1)[MAIN]
        rk = ranks(w)
        fr = friedmanchisquare(*[w[m].values for m in MAIN]).pvalue
        pv = {m: wilcoxon(w[m] - w["Random"]).pvalue for m in MAIN if m != "Random"}
        q = dict(zip(pv, bh(list(pv.values()))))
        best = rk.min()
        tab[b] = {
            m: dict(
                auc=float(w[m].mean()),
                rank=float(rk[m]),
                q=(float(q[m]) if m in q else None),
                p=(float(pv[m]) if m in pv else None),
                diff=float((w[m] - w["Random"]).mean()),
                in_cd=bool(rk[m] - best <= cd),
            )
            for m in MAIN
        }
        tab[b]["_friedman_p"] = float(fr)
    out["main_table"] = {str(b): v for b, v in tab.items()}
    P(
        f"\nMAIN TABLE (k={k} methods, Nemenyi CD={cd:.2f}); per budget: AUC / rank / q(BH, Wilcoxon vs Random)"
    )
    for m in MAIN:
        P(
            f"  {m:18s} "
            + " | ".join(
                f"{b}C {tab[b][m]['auc']:.3f} r{tab[b][m]['rank']:.2f}"
                + (f" q={tab[b][m]['q']:.3f}" if tab[b][m]["q"] is not None else "")
                for b in BUDGETS
            )
        )
    P("  Friedman p:", {b: f"{tab[b]['_friedman_p']:.1e}" for b in BUDGETS})
    # decomposition with K-Center
    dec = {}
    for b in BUDGETS:
        w = A.xs(b, level=1)
        s = w["Orig/KCenter"] - w["Random"]
        r = w[LUCOS] - w["Orig/KCenter"]
        dec[b] = dict(
            sel=float(s.mean()),
            sel_p=float(wilcoxon(s).pvalue),
            sel_ci=boot(s.values),
            rep=float(r.mean()),
            rep_p=float(wilcoxon(r).pvalue),
            rep_ci=boot(r.values),
            tot=float((w[LUCOS] - w["Random"]).mean()),
            # is one component larger than the other? paired test of dRepr - dSel over datasets
            # (review of Nov 2026: significance against zero alone does not order the two components)
            rep_minus_sel=float((r - s).mean()),
            rep_minus_sel_p=float(wilcoxon(r - s).pvalue),
        )
    out["decomposition"] = {str(b): v for b, v in dec.items()}
    P("\nDECOMPOSITION (K-Center): dSel = Orig-KC - Random, dRepr = LUCoS - Orig-KC")
    for b in BUDGETS:
        v = dec[b]
        P(
            f"  {b}C dSel {v['sel']:+.4f} p={v['sel_p']:.3g} | dRepr {v['rep']:+.4f} p={v['rep_p']:.3g} | total {v['tot']:+.4f}"
            f" | dRepr-dSel {v['rep_minus_sel']:+.4f} p={v['rep_minus_sel_p']:.3g}"
        )
    # rescue / boost
    rb = {}
    below_any = set()
    for b in BUDGETS:
        w = A.xs(b, level=1)
        resc = w["Orig/KCenter"] < w["Random"]
        below_any |= set(w.index[resc])
        r = w[LUCOS] - w["Orig/KCenter"]
        rb[b] = dict(
            n_rescue=int(resc.sum()),
            n_boost=int((~resc).sum()),
            rescue=float(r[resc].mean()),
            boost=float(r[~resc].mean()),
            mwu_p=float(mannwhitneyu(r[resc], r[~resc]).pvalue)
            if resc.sum() > 1 and (~resc).sum() > 1
            else None,
        )
    out["rescue_boost"] = {str(b): v for b, v in rb.items()}
    out["n_orig_kc_below_random_any"] = len(below_any)
    P("\nRESCUE/BOOST (Rescue = Orig-KC below Random)")
    for b in BUDGETS:
        v = rb[b]
        P(
            f"  {b}C rescue n={v['n_rescue']} dRepr {v['rescue']:+.4f} | boost n={v['n_boost']} dRepr {v['boost']:+.4f} | MWU p={v['mwu_p']:.2g}"
        )
    P("  datasets with Orig-KC below Random at some budget:", len(below_any), "of", nds)
    # same selector, latent - original
    ss = {}
    for s in SEL + ["KMedBuild"]:
        ss[s] = {}
        for b in BUDGETS:
            w = A.xs(b, level=1)
            e = (w[f"Latent/{s}"] - w[f"Orig/{s}"]).dropna()
            ss[s][str(b)] = dict(
                mean=float(e.mean()),
                ci=boot(e.values),
                w=int((e > 0).sum()),
                l=int((e < 0).sum()),
                p=float(wilcoxon(e).pvalue),
            )
    out["latent_minus_orig"] = ss
    P("\nLATENT - ORIGINAL, same selector")
    for s in ss:
        P(
            f"  {s:11s} "
            + " | ".join(f"{b}C {ss[s][str(b)]['mean']:+.3f} p={ss[s][str(b)]['p']:.3f}" for b in BUDGETS)
        )
    # vs Orig/KMed (the v1 baseline, now normalised) and vs Latent/KMed (v1 LUCoS)
    vs = {}
    for ref in ["Orig/KMed", "Latent/KMed"]:
        vs[ref] = {}
        for b in BUDGETS:
            w = A.xs(b, level=1)
            e = w[LUCOS] - w[ref]
            vs[ref][str(b)] = dict(
                mean=float(e.mean()),
                ci=boot(e.values),
                w=int((e > 0).sum()),
                l=int((e < 0).sum()),
                p=float(wilcoxon(e).pvalue),
            )
    out["lucos_vs_kmed"] = vs
    P("\nLUCoS (Latent/KCenter) vs K-Medoids")
    for ref in vs:
        P(
            f"  vs {ref:12s} "
            + " | ".join(
                f"{b}C {vs[ref][str(b)]['mean']:+.3f} p={vs[ref][str(b)]['p']:.3f}" for b in BUDGETS
            )
        )
    # robustness: LODO and progressive removal on mean AUC rank
    rob = {}
    for b in BUDGETS:
        w = A.xs(b, level=1)[MAIN]
        top = ranks(w).idxmin()
        r_l = ranks(w)[LUCOS]
        lodo_top, shift = [], []
        for ds in w.index:
            rr = ranks(w.drop(ds))
            lodo_top.append(rr.idxmin())
            shift.append(abs(rr[LUCOS] - r_l))
        prog = {}
        rs = np.random.RandomState(0)
        orders = [rs.permutation(w.index) for _ in range(20)]
        for frac in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            keep = int(round(len(w) * (1 - frac)))
            t1 = t2 = 0
            for o in orders:
                rr = ranks(w.loc[o[:keep]]).sort_values()
                t1 += rr.index[0] == LUCOS
                t2 += LUCOS in rr.index[:2]
            prog[frac] = (t1, t2)
        rob[b] = dict(
            full_top=top,
            lucos_rank_pos=int(list(ranks(w).sort_values().index).index(LUCOS)) + 1,
            lodo_changes=int(sum(t != top for t in lodo_top)),
            lodo_lucos_top=int(sum(t == LUCOS for t in lodo_top)),
            max_shift=float(max(shift)),
            progressive={str(f): v for f, v in prog.items()},
        )
    out["robustness"] = {str(b): v for b, v in rob.items()}
    P("\nROBUSTNESS (mean AUC rank among", len(MAIN), "methods)")
    for b in BUDGETS:
        v = rob[b]
        P(
            f"  {b}C top={v['full_top']} LUCoS position={v['lucos_rank_pos']} LODO: top changes {v['lodo_changes']}/{nds}, LUCoS top in {v['lodo_lucos_top']}/{nds}, max LUCoS rank shift {v['max_shift']:.2f}; progressive (top1,top2 of 20): "
            + " ".join(f"{int(float(f) * 100)}%:{t[0]},{t[1]}" for f, t in v["progressive"].items())
        )
    # metric agreement
    ma = {}
    for b in BUDGETS:
        rA = ranks(W["AUC"].xs(b, level=1)[MAIN])
        rC = ranks(W["ACC"].xs(b, level=1)[MAIN])
        rF = ranks(W["F1"].xs(b, level=1)[MAIN])
        rB = ranks(W["BalACC"].xs(b, level=1)[MAIN])
        ma[b] = dict(
            rho_acc=float(spearmanr(rA, rC)[0]),
            rho_f1=float(spearmanr(rA, rF)[0]),
            rho_balacc=float(spearmanr(rA, rB)[0]),
            lucos_pos_balacc=int(list(rB.sort_values().index).index(LUCOS)) + 1,
            top_balacc=rB.idxmin(),
            lucos_pos_acc=int(list(rC.sort_values().index).index(LUCOS)) + 1,
            lucos_pos_f1=int(list(rF.sort_values().index).index(LUCOS)) + 1,
            top_acc=rC.idxmin(),
            top_f1=rF.idxmin(),
        )
    out["metric_agreement"] = {str(b): v for b, v in ma.items()}
    P("\nMETRIC AGREEMENT (Spearman of method mean-rank vectors vs AUC; LUCoS position)")
    for b in BUDGETS:
        v = ma[b]
        P(
            f"  {b}C rho ACC {v['rho_acc']:.2f} F1 {v['rho_f1']:.2f} | LUCoS pos ACC {v['lucos_pos_acc']} F1 {v['lucos_pos_f1']} | top ACC {v['top_acc']} F1 {v['top_f1']}"
        )
    # ACC/F1 tables for appendix
    for met in [
        "ACC",
        "F1",
        "BalACC",
    ]:  # BalACC added to the script Nov 2026 (it was patched into the json by hand before)
        out[f"table_{met}"] = {
            str(b): {
                m: dict(
                    val=float(W[met].xs(b, level=1)[m].mean()),
                    rank=float(ranks(W[met].xs(b, level=1)[MAIN])[m]),
                )
                for m in MAIN
            }
            for b in BUDGETS
        }
    out["kmedbuild_auc"] = {
        str(b): float(A.xs(b, level=1)[s].mean()) for b in BUDGETS for s in ["Orig/KMedBuild"]
    }
    (HERE / "paper_stats.json").write_text(json.dumps(out, indent=1, default=str))
    (HERE / "paper_stats.txt").write_text("\n".join(txt))
    print("\n".join(txt))
    figures(A, dec, rb)


def figures(A, dec, rb):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    # Fig 3: paired delta LUCoS - Orig-KCenter per budget
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    data = [(A.xs(b, level=1)[LUCOS] - A.xs(b, level=1)["Orig/KCenter"]).values for b in BUDGETS]
    bp = ax.boxplot(
        data,
        widths=0.55,
        showmeans=True,
        meanline=True,
        patch_artist=True,
        medianprops=dict(color="k"),
        meanprops=dict(color="k", linestyle="--"),
    )
    for p_ in bp["boxes"]:
        p_.set_facecolor("#cfe0f3")
    ax.axhline(0, color="grey", lw=0.8)
    ps = [wilcoxon(x).pvalue for x in data]
    ax.set_xticks(range(1, 7))
    ax.set_xticklabels([f"{b}C\np={p:.2g}" for b, p in zip(BUDGETS, ps)], fontsize=7.5)
    for lab, p in zip(ax.get_xticklabels(), ps):
        lab.set_fontweight("bold" if p < 0.05 else "normal")
    ax.set_ylabel(r"$\Delta$AUC (LUCoS $-$ Original-KC)")
    ax.set_xlabel("Labeling budget")
    fig.tight_layout()
    fig.savefig(FIG / "v2_LUCoS_AUC_diff_boxplot.pdf")
    plt.close(fig)
    # Fig 4a: decomposition
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    x = np.arange(len(BUDGETS))
    wdt = 0.38

    def star(p):
        return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else ""

    s = [dec[b]["sel"] for b in BUDGETS]
    r = [dec[b]["rep"] for b in BUDGETS]
    ax.bar(x - wdt / 2, s, wdt, color="#4c78a8", label=r"$\Delta_\mathrm{Sel}$")
    ax.bar(
        x + wdt / 2, r, wdt, color="#f58518", label=r"$\Delta_\mathrm{Repr}$"
    )  # no hatch: invisible on short bars
    for i, b in enumerate(BUDGETS):
        for xo, v, p in [(-wdt / 2, s[i], dec[b]["sel_p"]), (wdt / 2, r[i], dec[b]["rep_p"])]:
            ax.annotate(
                star(p),
                (i + xo, v),
                xytext=(0, 2 if v >= 0 else -10),
                textcoords="offset points",
                ha="center",
                fontsize=11,
                fontweight="bold",
            )
    ax.set_ylim(min(min(s), min(r), 0) - 0.004, max(max(s), max(r)) + 0.005)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}C" for b in BUDGETS])
    ax.set_ylabel(r"Mean paired $\Delta$AUC")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "v2_fig4a_decomposition.pdf")
    plt.close(fig)
    # Fig 4b: rescue vs boost at the budget with the largest separation among 1-4C
    bsel = min([1, 2, 4], key=lambda b: rb[b]["mwu_p"] if rb[b]["mwu_p"] is not None else 1)
    w = A.xs(bsel, level=1)
    resc = w["Orig/KCenter"] < w["Random"]
    rr = w[LUCOS] - w["Orig/KCenter"]
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    bp = ax.boxplot(
        [rr[resc].values, rr[~resc].values], widths=0.5, patch_artist=True, medianprops=dict(color="k")
    )
    bp["boxes"][0].set_facecolor("#f9c99a")
    bp["boxes"][1].set_facecolor("#cfe0f3")
    for i, v in enumerate([rr[resc].values, rr[~resc].values], 1):
        ax.scatter(np.random.RandomState(0).normal(i, 0.05, len(v)), v, s=8, color="k", alpha=0.5)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks([1, 2])
    ax.set_xticklabels([f"Rescue (n={resc.sum()})", f"Boost (n={(~resc).sum()})"])
    ax.set_ylabel(rf"$\Delta_\mathrm{{Repr}}$ at {bsel}C")
    fig.tight_layout()
    fig.savefig(FIG / "v2_fig4b_rescue_boost.pdf")
    plt.close(fig)
    print("figures written; rescue/boost panel budget:", bsel)


if __name__ == "__main__":
    main()
