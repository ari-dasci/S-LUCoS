"""Check that every stored selection of the main run contains exactly the requested number of distinct instances.

Review of Nov 2026: the selections log records the requested size (n_selected_samples), not the size actually returned,
and _normalize_selected_indices applies np.unique to every selector, so a selector returning duplicates would silently
give a smaller context. This script reads the cached index files written by the run (one JSON per dataset and split,
keyed by budget and then seed) and counts selections whose distinct indices fall short of the budget.

    python3 check_selection_sizes.py [cache root]

Default root: artifacts/experiments/unsupervised_context_selection/data/checkpoints/Undersampling
ZCore caches scores (.npz) and takes the top K, so it always returns K distinct instances and is not read here.
Result of 2026-11-15 on the final run: selection_size_check.txt (0 short selections, 0 with duplicates).
"""

import collections
import glob
import json
import sys
from pathlib import Path

from lucos.utils.paths import undersampling_ckpt_folder

ROOT = sys.argv[1] if len(sys.argv) > 1 else str(undersampling_ckpt_folder)
stats = collections.defaultdict(
    lambda: [0, 0, 0, 0]
)  # selections, short (distinct < budget), with duplicates, total shortfall
for path in glob.glob(f"{ROOT}/*/*/tabarena-v0.1/*.json"):
    space, alg = Path(path).parts[-4:-2]
    with open(path) as f:
        cache = json.load(f)
    for budget, per_seed in cache.items():
        for seed, idx in per_seed.items():
            n_distinct = len(set(idx))
            s = stats[(space, alg)]
            s[0] += 1
            s[2] += int(len(idx) != n_distinct)
            if n_distinct < int(budget):
                s[1] += 1
                s[3] += int(budget) - n_distinct
print("space algorithm selections short_selections with_duplicates total_shortfall")
for (space, alg), s in sorted(stats.items()):
    print(space, alg, *s)
print(
    "TOTAL",
    sum(s[0] for s in stats.values()),
    "selections;",
    sum(s[1] for s in stats.values()),
    "short;",
    sum(s[2] for s in stats.values()),
    "with duplicates",
)
