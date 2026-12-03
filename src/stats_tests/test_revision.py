"""Tests of the analyses added in revision (src/sat_revision.py, site_acceptance clustered variance)."""
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import site_acceptance as SA  # noqa: E402
import sat_revision as R  # noqa: E402


def _brute_obuchowski(y, p, g):
    pos, neg, gp, gn = p[y], p[~y], g[y], g[~y]
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    th, v10, v01 = psi.mean(), psi.mean(1), psi.mean(0)
    ks = np.unique(g)
    I, M, N = ks.size, pos.size, neg.size
    s10 = np.array([v10[gp == k].sum() for k in ks])
    s01 = np.array([v01[gn == k].sum() for k in ks])
    mk = np.array([(gp == k).sum() for k in ks])
    nk = np.array([(gn == k).sum() for k in ks])
    S10 = I / ((I - 1) * M) * ((s10 - mk * th) ** 2).sum()
    S01 = I / ((I - 1) * N) * ((s01 - nk * th) ** 2).sum()
    S11 = I / (I - 1) * ((s10 - mk * th) * (s01 - nk * th)).sum()
    return th, S10 / M + S01 / N + 2 * S11 / (M * N)


def test_clustered_variance_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n, G = int(rng.integers(40, 300)), int(rng.integers(2, 10))
        g = rng.integers(0, G, n)
        y = rng.random(n) < 0.5
        p = np.round(rng.normal(size=n) + y + 0.5 * g / G, 2)          # ties on purpose
        if y.all() or (~y).all() or np.unique(g).size < 2:
            continue
        a, vh, vc, I = SA.auc_variance_clustered(y, p, g)
        th, vb = _brute_obuchowski(y, p, g)
        assert abs(vc - vb) < 1e-12 and I == np.unique(g).size
        assert abs(a - (th * y.sum() * (~y).sum() + 0.5) / (y.sum() * (~y).sum() + 1)) < 1e-12
        z, v, _, _ = SA.local_estimate(y[None], p[None])
        assert abs(z[0] - np.log(a / (1 - a))) < 1e-12                 # same AUROC as the published estimator


def test_incremental_reference_auroc():
    rng = np.random.default_rng(1)
    n = 2000
    g = rng.integers(0, 9, n)
    y = rng.random(n) < 0.4
    p = np.round(rng.normal(size=n) + 1.2 * y + 0.3 * g / 9, 2)
    full = lambda yy, pp: stats.mannwhitneyu(pp[yy], pp[~yy]).statistic / (yy.sum() * (~yy).sum())  # noqa: E731
    cnt = R._ucounts(p, y)
    idx = rng.choice(n, 150, replace=False)
    yi, pp, pn = y[idx], p[idx][y[idx]], p[idx][~y[idx]]
    inner = np.sum((pp[:, None] > pn[None, :]) + 0.5 * (pp[:, None] == pn[None, :]))
    ref = (cnt[y].sum() - cnt[idx].sum() + inner) / ((y.sum() - yi.sum()) * ((~y).sum() - (~yi).sum()))
    rest = np.setdiff1d(np.arange(n), idx)
    assert abs(ref - full(y[rest], p[rest])) < 1e-12
    U, n1, n0 = R._slide_u(p, y, g, np.arange(9))
    keep = np.ones(9, bool)
    keep[[2, 5]] = False
    sel = np.isin(g, np.where(keep)[0])
    assert abs(U[np.ix_(keep, keep)].sum() / (n1[keep].sum() * n0[keep].sum()) - full(y[sel], p[sel])) < 1e-12


def test_bootstrap_rows_and_rates():
    strata = np.array(["a", "a", "b", "b", "b"])
    W = R.boot_counts(strata, B=200, seed=0)
    assert np.all(W[0] == 1)
    assert np.all(W[1:, :2].sum(1) == 2) and np.all(W[1:, 2:].sum(1) == 3)   # cohort sizes kept
    cl = np.array([0, 0, 1, 2, 3, 4])
    val = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    r = R.rate(W, cl, np.ones(6, bool), val)
    assert abs(r[0] - val.mean()) < 1e-12


def test_equiv_labels_interpolation():
    pw_loc = np.array([[0.1, 0.3, 0.5, 0.7, 0.9]])
    pw_sat = np.array([[0.3, 0.5, 0.7, 0.9, 0.95]])
    eq = R.equiv_labels(pw_sat, pw_loc)
    assert abs(eq[0, 0] - 50) < 1e-9 and abs(eq[0, 1] - 100) < 1e-9 and abs(eq[0, 3] - 400) < 1e-9
    assert np.isinf(eq[0, 4])                                             # never reached with 400 labels
