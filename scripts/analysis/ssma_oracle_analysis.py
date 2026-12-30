"""SSMA oracle vs Random vs LUCoS on TabArena repeat 0 / fold 0 at 1C-4C, for TabPFN-3, TabICL v2 and TabFM.

Inputs: allmetrics_ssma_oracle.csv.gz (SSMA subsets replayed through our evaluators, eval_ssma stage) and the main
runs (allmetrics_v3_final / allmetrics_tabicl_final / allmetrics_tabfm_final), restricted to repeat 0 fold 0.
Random and LUCoS are averaged over their 5 seeds. Missing TabFM fits count as AUC 0.5 (as in Table 5).
Optional verification requires the separately archived TabPFN-3 reference scores.
Writes ssma_oracle.json.
"""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

import paper_stats as S

from analysis_paths import SUMMARIES as HERE, DATA

MODELS = [
    ("TabPFN-3", "TabPFNv3", "allmetrics_v3_final.csv.gz"),
    ("TabICL v2", "TabICLv2", "allmetrics_tabicl_final.csv.gz"),
    ("TabFM", "TabFM", "allmetrics_tabfm_final.csv.gz"),
]
B = [1, 2, 4]


def per_dataset(path, ev):
    d = pd.read_csv(DATA / path)
    d = d[(d.evaluator == ev) & (d.metric == "AUC") & (d.repeat == 0) & (d.fold == 0)].copy()
    sp = d.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = d.instance_selection_algorithm.map(lambda a: S.SHORT.get(a, a))
    d["method"] = np.where(al.isin(["Random", "All", "SSMAOracleSampler"]), al, sp + "/" + al)
    return d


def main():
    o = pd.read_csv(DATA / "allmetrics_ssma_oracle.csv.gz")
    out = {}
    for name, ev, path in MODELS:
        m = per_dataset(path, ev)
        C = m[m.method == "Random"].groupby("dataset_name")["n_selected_samples"].min()
        m["b"] = (m.n_selected_samples / m.dataset_name.map(C)).round().astype(int)
        w = (
            m[m.method.isin(["Random", S.LUCOS])]
            .groupby(["dataset_name", "b", "method"])["value"]
            .mean()
            .unstack("method")
        )
        s = o[(o.evaluator == ev) & (o.metric == "AUC")].copy()
        s["b"] = (s.n_selected_samples / s.dataset_name.map(C)).round().astype(int)
        s = s.set_index(["dataset_name", "b"])["value"]
        res = {}
        for b in B:
            x = w.xs(b, level=1).copy()
            x["SSMA"] = s.xs(b, level=1).reindex(x.index)
            n_missing = int(x["SSMA"].isna().sum())
            x["SSMA"] = x["SSMA"].fillna(0.5)
            gap, got = x.SSMA - x.Random, x[S.LUCOS] - x.Random
            res[f"{b}C"] = {
                "n": len(x),
                "ssma_missing_imputed": n_missing,
                "auc": {"Random": x.Random.mean(), "LUCoS": x[S.LUCOS].mean(), "SSMA": x.SSMA.mean()},
                "ssma_minus_random": {
                    "mean": gap.mean(),
                    "p": wilcoxon(gap).pvalue,
                    "w": int((gap > 0).sum()),
                },
                "lucos_minus_random": {"mean": got.mean(), "p": wilcoxon(got).pvalue},
                "ssma_minus_lucos": {
                    "mean": (x.SSMA - x[S.LUCOS]).mean(),
                    "p": wilcoxon(x.SSMA - x[S.LUCOS]).pvalue,
                    "w": int((x.SSMA > x[S.LUCOS]).sum()),
                },
                "share_of_oracle_gap": got.mean() / gap.mean(),
            }
        out[name] = res
    # recovery check: our AUC of the replayed subsets against independent reference scores
    if (DATA / "tabpfn_scores.csv").is_file():
        sib = pd.read_csv(DATA / "tabpfn_scores.csv")
        sib = sib[(sib.method == "sel") & (sib.model == "tabpfn")].set_index(["dataset", "budget_iC"])[
            "auc"
        ]
        ours = o[(o.evaluator == "TabPFNv3") & (o.metric == "AUC")].copy()
        m = per_dataset("allmetrics_v3_final.csv.gz", "TabPFNv3")
        C = m[m.method == "Random"].groupby("dataset_name")["n_selected_samples"].min()
        ours["b"] = (ours.n_selected_samples / ours.dataset_name.map(C)).round().astype(int)
        ours = ours.set_index(["dataset_name", "b"])["value"]
        j = pd.concat([ours.rename("ours"), sib.rename("sibling")], axis=1, join="inner")
        out["recovery_check"] = {
            "n": len(j),
            "spearman": spearmanr(j.ours, j.sibling)[0],
            "mean_abs_diff": float((j.ours - j.sibling).abs().mean()),
            "median_abs_diff": float((j.ours - j.sibling).abs().median()),
        }
    (HERE / "ssma_oracle.json").write_text(json.dumps(out, indent=1, default=float))
    for name in [n for n, *_ in MODELS]:
        for b, r in out[name].items():
            print(
                f"{name:9s} {b}: Random {r['auc']['Random']:.3f} LUCoS {r['auc']['LUCoS']:.3f} SSMA {r['auc']['SSMA']:.3f} | "
                f"SSMA-Rnd {r['ssma_minus_random']['mean']:+.3f} (p={r['ssma_minus_random']['p']:.1e}) | "
                f"SSMA-LUCoS {r['ssma_minus_lucos']['mean']:+.3f} (p={r['ssma_minus_lucos']['p']:.1e}, wins {r['ssma_minus_lucos']['w']}/{r['n']}) | "
                f"LUCoS share of oracle gap {r['share_of_oracle_gap']:.0%} | imputed {r['ssma_missing_imputed']}"
            )
    print("recovery check:", out.get("recovery_check", "optional tabpfn_scores.csv missing"))


if __name__ == "__main__":
    main()
