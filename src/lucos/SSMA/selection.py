"""Fixed-budget SSMA selection with class coverage."""

import numpy as np


def budget_select(
    X, y, evaluator, budget, pop_size=20, steps=200, patience=60, ls_attempts=8, random_state=0
):
    """Fixed-budget memetic instance selection.

    Select EXACTLY `budget` instances (>=1 per class, otherwise free per-class
    allocation) that maximise the evaluator score (validation AUC). Size is held
    fixed via size-preserving SWAP operators, so there is no reduction term.
    Returns (X_sel, y_sel, indices).
    """
    if pop_size < 2:
        raise ValueError("Tournament selection requires at least two individuals")
    rng = np.random.default_rng(random_state)
    X = np.asarray(X, float)
    y = np.asarray(y)
    N = len(y)
    if len(X) != N or y.ndim != 1:
        raise ValueError("SSMA requires one training label per feature row")
    classes = np.unique(y)
    C = len(classes)
    by_class = {c: np.where(y == c)[0] for c in classes}
    if not C or not C <= budget <= N:
        raise ValueError("Budget must allow one row per class and fit the search pool.")

    def make():
        g = np.zeros(N, int)
        for c in classes:
            g[rng.choice(by_class[c])] = 1
        need = budget - int(g.sum())
        if need > 0:
            inact = np.where(g == 0)[0]
            g[rng.choice(inact, size=min(need, len(inact)), replace=False)] = 1
        return g

    def score(g):
        idx = np.where(g == 1)[0]
        if len(np.unique(y[idx])) < C:
            return 0.0
        return evaluator.score(X[idx], y[idx])

    def protected(g):
        prot = set()
        act = np.where(g == 1)[0]
        for c in classes:
            ca = act[y[act] == c]
            if len(ca) == 1:
                prot.add(int(ca[0]))
        return prot

    def repair(g):
        act = np.where(g == 1)[0]
        present = set(y[act].tolist())
        for c in classes:
            if c not in present:
                g[rng.choice(by_class[c])] = 1
        while g.sum() > budget:
            rem = [i for i in np.where(g == 1)[0] if i not in protected(g)]
            if not rem:
                break
            g[rng.choice(rem)] = 0
        while g.sum() < budget:
            inact = np.where(g == 0)[0]
            if not len(inact):
                break
            g[rng.choice(inact)] = 1
        return g

    def swap(g):
        prot = protected(g)
        rem = [i for i in np.where(g == 1)[0] if i not in prot]
        inact = np.where(g == 0)[0]
        if rem and len(inact):
            g[rng.choice(rem)] = 0
            g[rng.choice(inact)] = 1

    pop = [make() for _ in range(pop_size)]
    fit = [score(g) for g in pop]
    bi = int(np.argmax(fit))
    best = (pop[bi].copy(), fit[bi])
    no_imp = 0
    for _ in range(steps):
        if no_imp >= patience:
            break

        def tour():
            a, b = rng.choice(pop_size, 2, replace=False)
            return a if fit[a] > fit[b] else b

        p1, p2 = tour(), tour()
        child = pop[p1].copy()
        mask = rng.random(N) < 0.5
        child[mask] = pop[p2][mask]
        child = repair(child)
        for _ in range(int(rng.integers(1, 4))):
            swap(child)
        child = repair(child)
        f = score(child)
        for _ in range(ls_attempts):  # first-improvement swaps
            cand = child.copy()
            swap(cand)
            fc = score(cand)
            if fc > f:
                child, f = cand, fc
        w = int(np.argmin(fit))
        if f > fit[w]:
            pop[w] = child
            fit[w] = f
        cb = int(np.argmax(fit))
        if fit[cb] > best[1]:
            best = (pop[cb].copy(), fit[cb])
            no_imp = 0
        else:
            no_imp += 1
    idx = np.where(best[0] == 1)[0]
    return X[idx], y[idx], idx
