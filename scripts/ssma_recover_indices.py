"""Recover fold positions from archived SSMA reduced sets. Only use trusted NPZ files."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lucos.utils.dataset import Benchmark  # import before anything that imports openml (sets the cache dir)

HERE = Path("artifacts/ssma")


def learn_maps(Xte_enc, raw_te):
    """per column: ('num', None) if values agree directly, else ('cat', {code: raw}) learned from the test fold"""
    maps = []
    for j, c in enumerate(raw_te.columns):
        col, enc = raw_te[c], Xte_enc[:, j]
        if pd.api.types.is_numeric_dtype(col) and str(col.dtype) != "category":
            v = col.to_numpy(float)
            ok = ~np.isnan(v)
            if np.allclose(enc[ok], v[ok], atol=1e-6):
                maps.append(("num", None))
                continue
        m, amb = {}, set()
        for code, val in zip(enc, col.astype(object)):
            val = None if pd.isna(val) else str(val)
            if val is None:
                continue  # imputed code for a missing value: says nothing about the map
            k = round(float(code), 6)
            if m.setdefault(k, val) != val:
                amb.add(k)  # one code, several raw values (unknown-in-train -> imputed code)
        for k in amb:
            del m[k]  # ambiguous codes leave the column unconstrained for that row
        maps.append(("cat", m))
    return maps


def main(setdir):
    files = sorted(Path(setdir, "reduced_sets").glob("*_f0_*C_sel.npz"))
    names = {f.name.rsplit("_f0_", 1)[0] for f in files}
    bench = Benchmark(
        suitename="tabarena-v0.1", only_classification=True, max_classes=10, ascending=True, lite=True
    )
    res, report = {}, {}
    if not files:
        raise FileNotFoundError("Expected reduced_sets/*_f0_*C_sel.npz")
    for ds in bench.get_datasets():
        if ds.name not in names:
            continue
        X, y, _, _ = ds.dataset.get_data(
            dataset_format="dataframe", target=ds.dataset.default_target_attribute
        )
        tr, te = ds.task.get_train_test_split_indices(fold=0)
        raw_tr, raw_te = X.iloc[tr], X.iloc[te]
        ytr, yte = y.iloc[tr].astype(str).to_numpy(), y.iloc[te].astype(str).to_numpy()
        res[ds.name], report[ds.name] = {}, {}
        for b in (1, 2, 4):
            z = np.load(Path(setdir, "reduced_sets", f"{ds.name}_f0_{b}C_sel.npz"), allow_pickle=False)
            Xte_enc = np.asarray(z["X_test"], float)
            assert Xte_enc.shape == raw_te.shape, (ds.name, Xte_enc.shape, raw_te.shape)
            maps = learn_maps(Xte_enc, raw_te)
            ymap = {}
            for code, val in zip(np.asarray(z["y_test"]), yte):
                assert ymap.setdefault(int(code), val) == val, (ds.name, "label map not a function")
            amb_n = [0, 0]  # rows with several candidates / of which the candidates differ
            pos, used = [], set()
            for xi, yi in zip(np.asarray(z["X"], float), np.asarray(z["y"])):
                m = ytr == ymap[int(yi)]
                for j, (kind, mp) in enumerate(maps):
                    col = raw_tr.iloc[:, j]
                    if kind == "num":
                        v = col.to_numpy(float)
                        m &= np.isnan(v) | (np.abs(v - xi[j]) < 1e-6)
                    else:
                        val = mp.get(round(float(xi[j]), 6))
                        if (
                            val is None
                        ):  # code never seen in test (e.g. imputed): leave column unconstrained
                            continue
                        m &= (
                            col.astype(object).map(lambda t: None if pd.isna(t) else str(t)).to_numpy()
                            == val
                        )
                cand = [p for p in np.flatnonzero(m) if p not in used]
                if not cand:
                    pos = None
                    break
                if (
                    len(cand) > 1
                ):  # ambiguous: harmless only if the candidates are identical rows with the same label
                    rows = raw_tr.iloc[cand].astype(str)
                    amb_n[0] += 1
                    amb_n[1] += int(not (rows.nunique() <= 1).all())
                pos.append(int(cand[0]))
                used.add(int(cand[0]))
            if pos is None:
                report[ds.name][str(b)] = "NO MATCH"
            else:
                res[ds.name][str(b)] = pos
                report[ds.name][str(b)] = (len(pos), amb_n[0], amb_n[1]) if amb_n[0] else len(pos)
        print(ds.name, report[ds.name], flush=True)
    HERE.mkdir(parents=True, exist_ok=True)
    bad = {k: v for k, v in report.items() if "NO MATCH" in v.values()}
    if bad or set(res) != names:
        raise ValueError(f"Unmatched datasets or budgets: {bad}, {names - set(res)}")
    (HERE / "ssma_oracle_indices.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("datasets:", len(res), "| unmatched: none")


if __name__ == "__main__":
    main(sys.argv[1])
