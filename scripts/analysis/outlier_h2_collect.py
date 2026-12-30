"""Collect the per-split outputs of outlier_h2.py (run on the LifeWatch host, standard library only).

    python3 outlier_h2_collect.py <outlier_h2_isaac dir> <dest dir>
writes <dest>/outlier_h2_selections.csv.gz (all selection rows) and <dest>/outlier_h2_splits.csv.gz (one row per split,
with the nested orig/lat diagnostics flattened to orig_q50, lat_ratio99_50, ...).
"""

import csv
import glob
import gzip
import json
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(src, "*.csv")))
with gzip.open(os.path.join(dst, "outlier_h2_selections.csv.gz"), "wt", newline="") as fo:
    w = None
    for f in files:
        with open(f, newline="") as fi:
            r = csv.reader(fi)
            head = next(r)
            if w is None:
                w = csv.writer(fo)
                w.writerow(head)
            for row in r:
                w.writerow(row)
rows = []
for f in sorted(glob.glob(os.path.join(src, "*.json"))):
    j = json.load(open(f))
    flat = {k: v for k, v in j.items() if not isinstance(v, dict)}
    for sp in ("orig", "lat"):
        for k, v in j[sp].items():
            flat[f"{sp}_{k}"] = v
    rows.append(flat)
keys = sorted({k for r in rows for k in r})
with gzip.open(os.path.join(dst, "outlier_h2_splits.csv.gz"), "wt", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
print(len(files), "selection files,", len(rows), "split files")
