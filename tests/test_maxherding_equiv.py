"""Reference equivalence checks for the paper selectors."""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_wine
from lucos.unsupervised_context_selection.instance_selection import MaxHerdingUnderSampler
from lucos.unsupervised_context_selection.instance_selection_ext import MaxHerdingLowMemUnderSampler


def test_equivalence():
    rs = np.random.RandomState(0)
    cases = {
        "gauss_3000x10": rs.randn(3000, 10),
        "discrete_2500x8": rs.randint(0, 3, (2500, 8)).astype(float),
        "dup_rows_1500x5": np.repeat(rs.randn(500, 5), 3, axis=0),
        "breast_cancer": load_breast_cancer().data,
        "wine_x10": np.repeat(load_wine().data, 10, axis=0) + 1e-3 * rs.randn(1780, 13),
        "gauss_5000x3_chunks": rs.randn(5000, 3),
    }
    MaxHerdingLowMemUnderSampler.CHUNK = 777  # force several uneven chunks
    ok = True
    for name, X in cases.items():
        X = X.astype(np.float32)
        ref = MaxHerdingUnderSampler(device="cpu")
        new = MaxHerdingLowMemUnderSampler(device="cpu")
        res = []
        for n in [64, 32, 8, 2]:  # pipeline order: largest budget first
            a = ref._compute_maxherding_indices(X, n, 42).tolist()
            b = new._compute_maxherding_indices(X, n, 42).tolist()
            res.append(a == b)
            ok &= a == b
        print(f"{name:22s} identical for n=64/32/8/2: {res}", flush=True)
    assert ok, "Selection equivalence failed"
