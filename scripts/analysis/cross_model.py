"""Cross-model check: the same cached selections evaluated by another downstream TFM (TabICL v2, TabFM) at 1C-4C.

usage: python cross_model.py <allmetrics.csv.gz> <evaluator name> <expected AUC rows per split> [--impute-failed]
Writes cross_<evaluator>.json next to this file. Same statistics as paper_stats.py (dataset-level means over seeds then
splits; Wilcoxon + BH within budget vs Random; mean ranks among the 13 main methods).
--large: budgets 8C/16C/32C instead of 1C/2C/4C (writes cross_<ev>[_imputed]_large.json).
--impute-failed: evaluations missing from a split (model failure) are filled with AUC 0.5 (constant prediction) and counted.
"""

import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import paper_stats as S

from analysis_paths import SUMMARIES as HERE


def main(path, ev, expected, impute, budgets=(1, 2, 4)):
    d = pd.read_csv(path)
    d = d[(d.evaluator == ev) & (d.metric == "AUC")].copy()
    rows = d.groupby(["dataset_name", "repeat", "fold"]).size()
    out = {
        "evaluator": ev,
        "n_splits": int(len(rows)),
        "rows_min": int(rows.min()),
        "rows_max": int(rows.max()),
        "incomplete_splits": int((rows < expected).sum()),
    }
    print(
        f"{ev}: {len(rows)} dataset-splits, AUC rows/split {rows.min()}-{rows.max()} (expected {expected}), incomplete {(rows < expected).sum()}"
    )
    sp = d.instance_selection_space.map({"OriginalSpace": "Orig", "TabClustPFNSpace": "Latent"})
    al = d.instance_selection_algorithm.map(S.SHORT)
    d["method"] = np.where(al.isin(["Random", "All"]), al, sp + "/" + al)
    C = d[al != "All"].groupby("dataset_name")["n_selected_samples"].min()
    d["b"] = (d.n_selected_samples / d.dataset_name.map(C)).round().astype(int)
    if min(budgets) >= 8:  # large runs start at 8C, so the smallest selection is 8C, not C
        d["b"] = d["b"] * 8
    d.loc[al == "All", "b"] = 0
    if impute:
        # complete grid = the design (every method, budget and seed seen on ANY dataset) crossed with every split of every
        # dataset. Fixed Nov 2026: the grid used to be built per dataset from the combinations observed for that dataset,
        # so a combination that failed on all 30 splits of a dataset (Random / Amazon_employee_access / 1C / seed 45
        # with TabFM) was missing from the grid and was neither counted nor imputed (556 of 147,030 reported instead of
        # 586 of 147,060).
        keys = ["dataset_name", "method", "b", "random_state"]
        design = d[["method", "b", "random_state"]].drop_duplicates()
        grid = d[["dataset_name", "repeat", "fold"]].drop_duplicates().merge(design, how="cross")
        full = grid.merge(d[keys + ["repeat", "fold", "value"]], on=keys + ["repeat", "fold"], how="left")
        miss = full.value.isna()
        out["imputed"] = int(miss.sum())
        out["imputed_by_dataset"] = full[miss].groupby("dataset_name").size().to_dict()
        out["imputed_by_budget"] = {int(k): int(v) for k, v in full[miss].groupby("b").size().items()}
        print(
            "imputed failed evaluations as AUC 0.5:",
            out["imputed"],
            out["imputed_by_dataset"],
            out["imputed_by_budget"],
        )
        full.loc[miss, "value"] = 0.5
        d = full.assign(metric="AUC")
    d = d.assign(metric="AUC")
    A = S.dataset_level(d, "AUC")
    res = {}
    for b in budgets:
        w = A.xs(b, level=1)[S.MAIN]
        rk = S.ranks(w)
        pv = {m: wilcoxon(w[m] - w["Random"]).pvalue for m in S.MAIN if m != "Random"}
        q = dict(zip(pv, S.bh(list(pv.values()))))
        r = {
            "auc": {m: float(w[m].mean()) for m in S.MAIN},
            "rank": {m: float(rk[m]) for m in S.MAIN},
            "q_vs_random": {m: float(q[m]) for m in q},
            "rank_order": list(rk.sort_values().index),
        }
        for name, a, ref in [
            ("lucos_minus_random", S.LUCOS, "Random"),
            ("kc_latent_minus_orig", S.LUCOS, "Orig/KCenter"),
            ("kmed_latent_minus_orig", "Latent/KMed", "Orig/KMed"),
            ("lucos_minus_orig_kmed", S.LUCOS, "Orig/KMed"),
            ("rdssmed_latent_minus_orig", "Latent/RDSSmed", "Orig/RDSSmed"),
            ("zcore_latent_minus_orig", "Latent/ZCore", "Orig/ZCore"),
        ]:
            e = (w[a] - w[ref]).dropna()
            r[name] = dict(
                mean=float(e.mean()),
                ci=S.boot(e.values),
                w=int((e > 0).sum()),
                l=int((e < 0).sum()),
                p=float(wilcoxon(e).pvalue),
            )
        res[str(b)] = r
        sig = [m for m in q if q[m] < 0.05 and w[m].mean() > w["Random"].mean()]
        print(
            f"{b}C: LUCoS rank pos {r['rank_order'].index(S.LUCOS) + 1} (top3 {r['rank_order'][:3]}); significant > Random after BH: {sig}"
        )
        for name in [
            "lucos_minus_random",
            "kc_latent_minus_orig",
            "kmed_latent_minus_orig",
            "lucos_minus_orig_kmed",
            "rdssmed_latent_minus_orig",
        ]:
            x = r[name]
            print(
                f"    {name:26s} {x['mean']:+.4f} [{x['ci'][0]:+.3f},{x['ci'][1]:+.3f}] {x['w']}/{x['l']} p={x['p']:.3f}"
            )
    out["budgets"] = res
    out["n_datasets"] = int(A.index.get_level_values(0).nunique())
    tag = ev.lower() + ("_imputed" if impute else "") + ("_large" if min(budgets) >= 8 else "")
    (HERE / f"cross_{tag}.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(
        sys.argv[1],
        sys.argv[2],
        int(sys.argv[3]),
        "--impute-failed" in sys.argv,
        budgets=(8, 16, 32) if "--large" in sys.argv else (1, 2, 4),
    )
