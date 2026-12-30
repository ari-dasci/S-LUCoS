"""Reference equivalence checks for the paper selectors."""

import sys
import importlib.util
import time
import os
import numpy as np
from pathlib import Path
import pytest

libs = Path(os.environ.get("LUCOS_REFERENCE_LIBS", Path(__file__).resolve().parents[1] / "libs"))
if not (libs / "RDSS" / "RDSS.py").exists():
    pytest.skip("Set LUCOS_REFERENCE_LIBS to the paper reference libraries", allow_module_level=True)
sys.path.insert(0, str(libs / "RDSS"))
from RDSS import khsample, gaussiankernel  # noqa: E402
from lucos.unsupervised_context_selection import instance_selection_ext as ext  # noqa: E402


def reference_kernel(*args, **kwargs):
    # The upstream scalar assignment assumes NumPy 1.x. Isaac's reference
    # applies .item() to the same 1x1 case; keep the submodule untouched.
    values = gaussiankernel(*args, **kwargs)
    return values.item() if values.shape == (1, 1) else values


def test_equivalence():
    rs = np.random.RandomState(0)
    ok = True
    for N, d, scale in [(300, 5, 1.0), (500, 12, 0.3), (400, 30, 0.1), (250, 3, 2.0)]:
        X = rs.randn(N, d) * scale
        for n in [2, 8, 32]:
            a = 1 - 1 / np.sqrt(n)
            ref, _ = khsample(X.copy(), reference_kernel, n=n, alpha=a)
            new = ext.rdss_khsample_chunked(X, n, a, gamma=0.5, chunk=97)
            same = list(ref) == list(new)
            ok &= same
            print(flush=True)
            print(f"RDSS N={N} d={d} scale={scale} n={n}: identical={same}")

    spec = importlib.util.spec_from_file_location("_zc_ref", libs / "zcore/core/coreset/zcore.py")
    zc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(zc)
    from types import SimpleNamespace

    args = SimpleNamespace(sample_dim=2, redund_nn=1000, redund_exp=4, dataset="t", trial=0)
    for N, d in [(400, 6), (1500, 20)]:
        E = rs.randn(N, d)  # continuous, tie-free
        info = zc.embedding_preprocess(E)
        zc.init_worker(E)
        np.random.seed(123)
        ref = zc.sample_score(args, info, 3000, 0)
        ext._zc_init(E)
        new = ext._zc_sample_score(123, 2, 1000, 4, info, 3000)
        diff = np.abs(ref - new).max()
        ok &= diff < 1e-9
        print(f"ZCore sample_score tie-free N={N} d={d}: max|diff|={diff:.3g}")
    # tie-heavy (discrete) data: tie-break difference vs seed-to-seed difference, top-K overlap
    E = rs.randint(0, 3, size=(2000, 12)).astype(float) + 0.0
    info = zc.embedding_preprocess(E)

    def ref_scores(seed, n=20000):
        zc.init_worker(E)
        np.random.seed(seed)
        return zc.sample_score(args, info, n, 0)

    def new_scores(seed, n=20000):
        ext._zc_init(E)
        return ext._zc_sample_score(seed, 2, 1000, 4, info, n)

    def top(s, k=64):
        return set(np.argsort(-s, kind="stable")[:k])

    r1, n1, r2 = ref_scores(11), new_scores(11), ref_scores(12)
    print(
        f"ZCore tie-heavy top-64 overlap: ref-vs-new(same seed)={len(top(r1) & top(n1))}/64, "
        f"ref seed11-vs-seed12={len(top(r1) & top(r2))}/64, max|ref-new|={np.abs(r1 - n1).max():.3g}"
    )
    ok &= np.abs(r1 - n1).max() < 1e-9

    E = rs.randn(3000, 16)
    t = time.time()
    s1 = ext.zcore_scores_seeded(E, 7, n_sample=64000, num_workers=2)
    t1 = time.time() - t
    s2 = ext.zcore_scores_seeded(E, 7, n_sample=64000, num_workers=2)
    s3 = ext.zcore_scores_seeded(E, 8, n_sample=64000, num_workers=2)
    print(
        f"ZCore seeded: same seed identical={np.array_equal(s1, s2)}, other seed top-50 overlap="
        f"{len(set(np.argsort(-s1)[:50]) & set(np.argsort(-s3)[:50]))}/50, {t1:.1f}s"
    )
    ok &= np.array_equal(s1, s2)
    assert ok, "Selection equivalence failed"
