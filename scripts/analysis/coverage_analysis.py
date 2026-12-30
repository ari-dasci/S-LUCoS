"""Class coverage of the selected contexts and the class-balanced reference (review of Nov 2026).

    python coverage_analysis.py      -> coverage.json, coverage.txt, artifacts/paper/tables/v2_coverage_table.tex

Inputs (all in this folder):
  allmetrics_v3_final.csv.gz          TabPFN-3 metrics of every selection (main study)
  selections_v3_final.csv.gz          per-selection log of the main study: UCD = fraction of the C classes present in the
                                      selected context, selection_time, imbalance_ratio (pulled from LifeWatch)
  allmetrics_balanced_oracle.csv.gz   TabPFN-3 metrics of class-balanced random selection (stage eval_bal, config
  selections_balanced_oracle.csv.gz   balanced_oracle.yaml): floor(K/C) random instances per class,
                                      5 seeds, 1C/2C/4C, all 30 splits. It uses the labels, so it is a reference, not a
                                      competitor.

Decomposition of a difference in mean AUC between two selectors L and R on one dataset and budget, stratified by the
number k of classes in the context (q(k) = share of contexts with k classes, A(k) = mean AUC of those contexts):
    A_L - A_R = sum_k (q_L(k) - q_R(k)) A_R(k)   [coverage term: L's class counts, R's AUC at each count]
              + sum_k q_L(k) (A_L(k) - A_R(k))   [quality term: better instances at equal class count]
Counts that R never reaches take L's mean AUC (that mass is assigned to the coverage term). On binary datasets this is
the covered/uncovered split (a one-class context has AUC 0.5). It is a descriptive identity, not a causal model.
"""

import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analysis_paths import SUMMARIES as HERE, DATA, PAPER

import paper_stats as S

TABLE = PAPER / "tables" / "v2_coverage_table.tex"
K = [
    "dataset_name",
    "repeat",
    "fold",
    "instance_selection_space",
    "instance_selection_algorithm",
    "n_selected_samples",
    "random_state",
]
BUD = [1, 2, 4]
SHOW = ["Random", "Orig/KMed", "Latent/KMed", "Orig/KCenter", S.LUCOS]


def label(df):
    sp = df.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = df.instance_selection_algorithm.map({**S.SHORT, "RandomUnderSamplerBalanced": "Balanced"})
    return pd.Series(np.where(al.isin(["Random", "All", "Balanced"]), al, sp + "/" + al), index=df.index)


def wil(x):
    x = np.asarray(x, float)
    return float(wilcoxon(x).pvalue) if (x != 0).sum() > 5 else float("nan")


def main():
    out, txt = {}, []

    def P(*a):
        return txt.append(" ".join(str(x) for x in a))

    sel = pd.read_csv(DATA / "selections_v3_final.csv.gz")
    sel["method"] = label(sel)
    sel = sel[sel.method != "All"]
    C = sel.groupby("dataset_name").n_selected_samples.min()  # budget 1C selects C instances
    sel["b"] = (sel.n_selected_samples / sel.dataset_name.map(C)).round().astype(int)
    sel["ncls"] = sel.dataset_name.map(C)
    sel["k"] = (sel.UCD * sel.ncls).round().astype(int)
    sel["full"] = sel.k == sel.ncls
    binary = C[C == 2].index
    P(f"selections {len(sel)} | datasets {C.size} (binary {len(binary)}, multiclass {int((C > 2).sum())})")

    met = pd.read_csv(DATA / "allmetrics_v3_final.csv.gz")
    met = met[met.evaluator == "TabPFNv3"]
    j = sel.merge(met[met.metric == "AUC"][K + ["value"]], on=K, how="inner")
    assert len(j) == len(sel), "selections without a TabPFN-3 AUC"
    # a one-class binary context gives AUC 0.5 exactly (no model is fitted)
    jb = j[j.ncls == 2]
    out["binary_onecls_auc_is_half"] = float(np.isclose(jb[~jb.full].value, 0.5).mean())
    out["binary_full_auc_is_half"] = int(np.isclose(jb[jb.full].value, 0.5).sum())

    # 1. coverage rates
    cov = {}
    for grp, mask, col in [
        ("binary_full", sel.ncls == 2, "full"),
        ("multiclass_ucd", sel.ncls > 2, "UCD"),
        ("multiclass_full", sel.ncls > 2, "full"),
    ]:
        t = (
            sel[mask]
            .groupby(["dataset_name", "method", "b"])[col]
            .mean()
            .groupby(["method", "b"])
            .mean()
            .unstack("b")
        )
        cov[grp] = {m: {int(b): float(t.loc[m, b]) for b in [1, 2, 4, 8, 16, 32]} for m in t.index}
        P(f"\n[coverage] {grp} (mean over datasets)")
        P(t.reindex(SHOW).round(3).to_string())
    out["coverage"] = cov

    # 2. decomposition, stratified by number of classes covered
    def decomp(L, R, b, mask):
        rows = []
        x = j[(j.b == b) & mask]
        for ds, g in x.groupby("dataset_name"):
            lhs, rhs = g[g.method == L], g[g.method == R]
            if lhs.empty or rhs.empty:
                continue
            qL, qR = lhs.k.value_counts(normalize=True), rhs.k.value_counts(normalize=True)
            AL, AR = lhs.groupby("k").value.mean(), rhs.groupby("k").value.mean()
            lv = qL.index.union(qR.index)
            ARf = AR.reindex(lv).fillna(AL.reindex(lv))
            c = float(((qL.reindex(lv, fill_value=0) - qR.reindex(lv, fill_value=0)) * ARf).sum())
            rows.append((ds, lhs.value.mean() - rhs.value.mean(), c))
        t = pd.DataFrame(rows, columns=["ds", "tot", "cov"]).set_index("ds")
        t["qual"] = t.tot - t["cov"]
        return dict(
            n=len(t),
            total=float(t.tot.mean()),
            total_p=wil(t.tot),
            coverage=float(t["cov"].mean()),
            coverage_p=wil(t["cov"]),
            quality=float(t.qual.mean()),
            quality_p=wil(t.qual),
            coverage_share=float(t["cov"].mean() / t.tot.mean()),
        )

    dec = {}
    for R in ["Random", "Latent/KMed", "Orig/KMed", "Orig/KCenter"]:
        for grp, mask in [("all", j.ncls > 0), ("binary", j.ncls == 2), ("multiclass", j.ncls > 2)]:
            for b in BUD:
                v = decomp(S.LUCOS, R, b, mask)
                dec[f"{R}|{grp}|{b}"] = v
                P(
                    f"[decomp] LUCoS - {R:13s} {grp:10s} {b}C n={v['n']:2d}: total {v['total']:+.4f} (p={v['total_p']:.2g}) = coverage "
                    f"{v['coverage']:+.4f} (p={v['coverage_p']:.2g}) + quality {v['quality']:+.4f} (p={v['quality_p']:.2g}) | share {v['coverage_share']:.0%}"
                )
    out["decomposition"] = dec

    # 3. class-balanced reference vs Random, LUCoS and the Random contexts that happen to cover every class
    orc = pd.read_csv(DATA / "allmetrics_balanced_oracle.csv.gz")
    osel = pd.read_csv(DATA / "selections_balanced_oracle.csv.gz")
    out["balanced_n_contexts"] = int(len(osel))
    out["balanced_all_classes"] = float(np.isclose(osel.UCD, 1).mean())
    out["balanced_n_fits_auc"] = int((orc.metric == "AUC").sum())
    d = pd.concat([met, orc])
    d["method"] = label(d)
    d["b"] = (d.n_selected_samples / d.dataset_name.map(C)).round().astype(int)
    d = d[d.b.isin(BUD) & (d.method != "All")]
    rc = d[d.method == "Random"].merge(sel[sel.method == "Random"][K + ["full"]], on=K)
    d = pd.concat([d, rc[rc.full].drop(columns="full").assign(method="Random|covered")])
    ref = {}
    for metric in ["AUC", "BalACC"]:
        t = d[d.metric == metric].groupby(["dataset_name", "b", "method"]).value.mean().unstack("method")
        for b in BUD:
            y = t.xs(b, level="b")
            e = {
                m: float(y[m].mean())
                for m in ["Random", "Orig/KMed", "Latent/KMed", S.LUCOS, "Random|covered", "Balanced"]
            }
            dl = y["Balanced"] - y[S.LUCOS]
            e.update(
                bal_minus_lucos=float(dl.mean()),
                bal_minus_lucos_p=wil(dl),
                bal_wins=int((dl > 0).sum()),
                n=int(len(y)),
                lucos_share_of_gap=float(
                    (y[S.LUCOS] - y["Random"]).mean() / (y["Balanced"] - y["Random"]).mean()
                ),
            )
            for ref_m in ["Random", "Latent/KMed", "Orig/KMed"]:
                z = y[S.LUCOS] - y[ref_m]
                e[f"lucos_minus_{ref_m}"] = float(z.mean())
                e[f"lucos_minus_{ref_m}_p"] = wil(z)
            yc = y.dropna(subset=["Random|covered"])
            z = yc["Balanced"] - yc["Random|covered"]
            e.update(bal_minus_covered=float(z.mean()), bal_minus_covered_p=wil(z), n_covered=int(len(yc)))
            for grp, gm in [("binary", C[y.index] == 2), ("multiclass", C[y.index] > 2)]:
                yy = y[gm.values]
                dd = yy["Balanced"] - yy[S.LUCOS]
                e[f"{grp}_bal_minus_lucos"] = float(dd.mean())
                e[f"{grp}_bal_minus_lucos_p"] = wil(dd) if len(yy) > 5 else float("nan")
                e[f"{grp}_bal_wins"] = int((dd > 0).sum())
                e[f"{grp}_n"] = int(len(yy))
            ref[f"{metric}|{b}"] = e
            P(
                f"[balanced] {metric} {b}C: "
                + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.items())
            )
    out["balanced_reference"] = ref

    # 4. selection cost per split, summed over the six budgets (selectors reuse work across budgets)
    s2 = sel.assign(seed=sel.random_state.fillna(-1))
    c = (
        s2.groupby(["dataset_name", "repeat", "fold", "method", "seed"])
        .selection_time.sum()
        .groupby(["dataset_name", "method"])
        .median()
    )
    cost = c.groupby("method").median().sort_values()
    out["selection_seconds_per_split"] = {m: float(v) for m, v in cost.items()}
    P(
        "\n[cost] median seconds per split, all six budgets, excluding the encoder pass:\n"
        + cost.round(3).to_string()
    )

    (HERE / "coverage.json").write_text(json.dumps(out, indent=1))
    (HERE / "coverage.txt").write_text("\n".join(txt))
    print("\n".join(txt))
    table(out)


def table(o):
    cv, dc, rf = o["coverage"], o["decomposition"], o["balanced_reference"]

    def f2(v):
        return f"{v:.2f}"

    def f3(v):
        return f"{v:.3f}"

    def z0(v):
        return 0.0 if abs(v) < 5e-4 else v  # no "-0.000"

    def sg(v, p):
        return f"$\\mathbf{{{z0(v):+.3f}}}$" if p < 0.05 else f"${z0(v):+.3f}$"

    name = {
        "Random": "Random",
        "Orig/KMed": "$K$-Medoids, original space",
        "Latent/KMed": "$K$-Medoids, latent space",
        "Orig/KCenter": "$K$-Center, original space",
        S.LUCOS: "LUCoS",
    }
    L = [
        r"\begin{table}[!tbp]",
        r"\centering",  # tall table: allow a float page, or it drifts to the end
        r"\caption{\newr{Class coverage and the class-balanced reference (TabPFN-3, 38 datasets, 30 splits, five seeds). "
        r"(a) Share of contexts that contain both classes (30 binary datasets) and mean fraction of the classes present in a "
        r"context (8 multiclass datasets). (b) AUC gain of LUCoS split into a coverage term and a quality term "
        r"(Section~\ref{subsec:exp_coverage}); bold: Wilcoxon $p < 0.05$ over the 38 datasets, uncorrected. "
        r"(c) Mean AUC and balanced accuracy of Random, of the Random contexts that happen to contain every class (averaged over "
        rf"the {o['balanced_reference']['AUC|1']['n_covered']}, {o['balanced_reference']['AUC|2']['n_covered']} and "
        rf"{o['balanced_reference']['AUC|4']['n_covered']} datasets where such contexts occur), of LUCoS, "
        r"and of class-balanced random selection, which uses the labels and is a reference, not a deployable method.}}",
        r"\label{tab:coverage}",
        r"\footnotesize",
        r"\newr{\begin{tabular}{lccc}",
        r"\toprule",
        r" & 1C & 2C & 4C \\",
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{(a) Class coverage of the selected contexts}} \\",
        r"\multicolumn{4}{l}{\quad Binary datasets: share of contexts with both classes} \\",
    ]
    for m in SHOW:
        L.append(f"\\quad {name[m]} & " + " & ".join(f2(cv["binary_full"][m][b]) for b in BUD) + r" \\")
    L.append(r"\multicolumn{4}{l}{\quad Multiclass datasets: mean fraction of classes present} \\")
    for m in SHOW:
        L.append(f"\\quad {name[m]} & " + " & ".join(f2(cv["multiclass_ucd"][m][b]) for b in BUD) + r" \\")
    L += [
        r"\midrule",
        r"\multicolumn{4}{l}{\textit{(b) AUC difference of LUCoS = coverage term + quality term}} \\",
    ]
    for R, lab in [
        ("Random", "LUCoS $-$ Random"),
        ("Latent/KMed", "LUCoS $-$ $K$-Medoids (latent)"),
        ("Orig/KCenter", "LUCoS $-$ $K$-Center (original)"),
    ]:
        L.append(
            f"\\quad {lab} & "
            + " & ".join(sg(dc[f"{R}|all|{b}"]["total"], dc[f"{R}|all|{b}"]["total_p"]) for b in BUD)
            + r" \\"
        )
        L.append(
            r"\quad\quad coverage term & "
            + " & ".join(sg(dc[f"{R}|all|{b}"]["coverage"], dc[f"{R}|all|{b}"]["coverage_p"]) for b in BUD)
            + r" \\"
        )
        L.append(
            r"\quad\quad quality term & "
            + " & ".join(sg(dc[f"{R}|all|{b}"]["quality"], dc[f"{R}|all|{b}"]["quality_p"]) for b in BUD)
            + r" \\"
        )
    L += [r"\midrule", r"\multicolumn{4}{l}{\textit{(c) Label-using reference}} \\"]
    for metric, mlab in [("AUC", "AUC"), ("BalACC", "Balanced accuracy")]:
        L.append(f"\\multicolumn{{4}}{{l}}{{\\quad {mlab}}} \\\\")
        for m, lab in [
            ("Random", "Random"),
            ("Random|covered", "Random, contexts with every class"),
            (S.LUCOS, "LUCoS"),
            ("Balanced", "Class-balanced random"),
        ]:
            L.append(f"\\quad {lab} & " + " & ".join(f3(rf[f"{metric}|{b}"][m]) for b in BUD) + r" \\")
    L += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]  # whole table in \newr: new in the Nov 2026 revision
    TABLE.write_text(
        "% generated by scripts/analysis/coverage_analysis.py\n" + "\n".join(L) + "\n", encoding="utf-8"
    )
    print("table written:", TABLE)


if __name__ == "__main__":
    main()
