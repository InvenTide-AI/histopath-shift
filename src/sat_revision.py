"""Additional validation of the site acceptance test (SAT), added in revision.

Every analysis here reuses the SAT of `site_acceptance.py` unchanged (development prior, Hanley-McNeil local
estimate, posterior, decision rule). What is new is how the test is exercised and summarized:

  draws      Replays the published validation draws exactly (same RNG keys, same order), and stores for every run,
             sample size m, target T and rule the full acceptance curve over the decision threshold, so that rules
             can be compared at MATCHED false-acceptance rates. It also runs the SAT on two threshold-dependent
             metrics, sensitivity and specificity at the probability threshold 0.5, with the same random-effects
             prior on the logit scale and a binomial local estimate.
  report     Operating characteristics with 95% intervals from a cluster bootstrap that resamples held-out SITES
             (all methods and seeds tested at one site move together), stratified by cohort; paired differences
             between the SAT and local labels alone with bootstrap p-values; power at matched false acceptance;
             labels needed for a given power, per cohort and target.
  prevalence Planner and decision rule when the local sample is not class-balanced (prevalence 0.1-0.5).
  rescue     What happens to sites that fail: how often unsupervised adaptation (BN-adapt) or another method
             would have reached the target, and how often the test can positively reject a site.

    python src/sat_revision.py draws  --tier S --snap $SNAP --out results/sat_revision
    python src/sat_revision.py report --tier S --out results/sat_revision
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats
from scipy.special import expit, logit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import site_acceptance as SA  # noqa: E402

REPO = os.path.dirname(HERE)
TARGETS = (0.80, 0.85, 0.90)
MS = (25, 50, 100, 200, 400)
DRAWS = 200
RULES = ("sat", "robust", "local")
# decision statistic on the probit scale: accept iff q >= z_{0.95} = 1.645 (nominal rules)
Q_GRID = np.round(np.arange(-4.0, 12.0001, 0.025), 4)
Q_NOM = float(stats.norm.isf(0.05))
COHORT_TEX = {"c17": "Camelyon17", "canine": "Canine cSCC", "midog21sn": "MIDOG 2021", "midogpp": "MIDOG++"}
COHORTS = ("c17", "canine", "midog21sn", "midogpp")
MAIN_PROBES = ("probe_resnet50_imagenet", "probe_resnet50_lunit_bt", "probe_vit_s16_lunit_dino")


# ============================================================================ helpers
def q_above(post, t_logit):
    """Probit of the posterior probability P(theta >= t), computed from the lower tail so that it stays exact
    when the probability is within 1e-16 of one."""
    below = (post["w"] * stats.norm.cdf((t_logit - post["mean"]) / post["sd"])).sum(1)
    return stats.norm.isf(np.clip(below, 1e-300, 1.0))


def curve(q):
    """Acceptance fraction over the draws (rows of q) at every threshold of Q_GRID. q: (draws,)."""
    q = np.sort(q[np.isfinite(q)])
    if q.size == 0:
        return np.full(Q_GRID.size, np.nan)
    return 1.0 - np.searchsorted(q, Q_GRID, side="left") / q.size


def prop_logit(x, n):
    """Continuity-corrected proportion on the logit scale with its delta-method variance (binomial)."""
    x = np.asarray(x, float)
    n = np.asarray(n, float)
    p = (x + 0.5) / (n + 1.0)
    return logit(p), 1.0 / ((n + 1.0) * p * (1 - p))


def sens_spec(y, p, thr=0.5):
    yhat = p >= thr
    return float(yhat[y].mean()), float((~yhat[~y]).mean())


ALL_PROBES = False     # set by --all_probes: also the recent foundation-model probes (records under $V2/revision/fm)


def runs_of(snap, tier, cohort):
    """{arm: {(fold, seed): (truth_auc, sens, spec, y, p)}} for the final runs of one tier and cohort."""
    out = {}
    for (arm, f, s), (_, pp) in sorted(SA._records(snap, tier, cohort).items()):
        if arm.startswith("probe_") and arm not in MAIN_PROBES and not ALL_PROBES:
            continue
        d = np.load(pp)
        y, p = d["y_ood_test"].astype(bool), np.nan_to_num(d["p_ood_test_id"].astype(float), nan=0.5)
        auc = float(stats.mannwhitneyu(p[y], p[~y]).statistic / (y.sum() * (~y).sum()))
        se, sp = sens_spec(y, p)
        out.setdefault(arm, {})[(f, s)] = (auc, se, sp, y, p)
    return out


def dev_prior(vals, folds, seeds, t, clip=1e-4):
    Z = np.array([[logit(np.clip(vals[(f, s)], clip, 1 - clip)) for s in seeds] for f in folds if f != t])
    return SA.fit_prior(Z)


# ============================================================================ draws
def draws(snap, tier, cohorts, out_dir, seed=0):
    """Replay the published draws; store acceptance curves and nominal decisions."""
    os.makedirs(out_dir, exist_ok=True)
    meta, curves, nominal, thr, rejects = [], [], [], [], []
    t0 = time.time()
    for cohort in cohorts:
        R = runs_of(snap, tier, cohort)
        for arm, runs in R.items():
            folds = sorted({f for f, _ in runs})
            seeds = sorted({s for _, s in runs})
            for t in folds:
                prior = dev_prior({k: v[0] for k, v in runs.items()}, folds, seeds, t)
                rprior = SA.robustify(prior)
                # threshold metrics: priors on logit sensitivity / specificity (same random-effects model)
                pse = dev_prior({k: v[1] for k, v in runs.items()}, folds, seeds, t, clip=1e-3)
                psp = dev_prior({k: v[2] for k, v in runs.items()}, folds, seeds, t, clip=1e-3)
                for s in seeds:
                    auc, se, sp, y, p = runs[(t, s)]
                    rng = SA._run_rng(seed, tier, cohort, arm, t, s)
                    n = y.size
                    cv = np.full((len(MS), len(TARGETS), len(RULES), Q_GRID.size), np.nan, np.float32)
                    nom = np.full((len(MS), len(TARGETS), len(RULES)), np.nan, np.float32)
                    rej = np.full((len(MS), len(TARGETS), len(RULES)), np.nan, np.float32)   # P(AUROC >= T) <= 0.05
                    th = np.full((len(MS), len(TARGETS), 4), np.nan, np.float32)   # sens sat/local, spec sat/local
                    p0 = SA.posterior(prior)
                    dev_acc = [float(q_above(p0, logit(T))[0] >= Q_NOM) for T in TARGETS]
                    for i, m in enumerate(MS):
                        idx = np.stack([rng.choice(n, size=m, replace=False) for _ in range(DRAWS)])
                        yy, pp = y[idx], p[idx]
                        z, v, n1, n0 = SA.local_estimate(yy, pp)
                        ok = np.isfinite(z)
                        z, v = z[ok], v[ok]
                        post, rpost = SA.posterior(prior, z, v), SA.posterior(rprior, z, v)
                        # threshold metrics at 0.5
                        hit = pp[ok] >= 0.5
                        pos, neg = yy[ok], ~yy[ok]
                        zse, vse = prop_logit((hit & pos).sum(1), pos.sum(1))
                        zsp, vsp = prop_logit((~hit & neg).sum(1), neg.sum(1))
                        for j, T in enumerate(TARGETS):
                            tl = logit(T)
                            qs = {"sat": q_above(post, tl), "robust": q_above(rpost, tl), "local": (z - tl) / np.sqrt(v)}
                            for k, r in enumerate(RULES):
                                cv[i, j, k] = curve(qs[r])
                                nom[i, j, k] = float(np.mean(qs[r] >= Q_NOM))
                                rej[i, j, k] = float(np.mean(qs[r] <= -Q_NOM))
                            th[i, j, 0] = np.mean(q_above(SA.posterior(pse, zse, vse), tl) >= Q_NOM)
                            th[i, j, 1] = np.mean((zse - tl) / np.sqrt(vse) >= Q_NOM)
                            th[i, j, 2] = np.mean(q_above(SA.posterior(psp, zsp, vsp), tl) >= Q_NOM)
                            th[i, j, 3] = np.mean((zsp - tl) / np.sqrt(vsp) >= Q_NOM)
                    meta.append(dict(tier=tier, cohort=cohort, arm=arm, fold=t, seed=s, truth=auc, sens=se, spec=sp,
                                     dev_center=float(expit(prior["center"])),
                                     **{f"dev_acc_{T}": a for T, a in zip(TARGETS, dev_acc)}))
                    curves.append(cv)
                    nominal.append(nom)
                    rejects.append(rej)
                    thr.append(th)
            print(f"[{tier}/{cohort}/{arm}] {len(meta)} runs, {time.time() - t0:.0f}s", flush=True)
    import pandas as pd
    pd.DataFrame(meta).to_csv(os.path.join(out_dir, f"runs_{tier}.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, f"curves_{tier}.npz"), curves=np.stack(curves),
                        nominal=np.stack(nominal), reject=np.stack(rejects), thr=np.stack(thr), q_grid=Q_GRID, ms=np.array(MS),
                        targets=np.array(TARGETS), rules=np.array(RULES))


def load(out_dir, tier):
    import pandas as pd
    meta = pd.read_csv(os.path.join(out_dir, f"runs_{tier}.csv"))
    d = np.load(os.path.join(out_dir, f"curves_{tier}.npz"))
    return meta, {k: d[k] for k in d.files}


# ============================================================================ cluster bootstrap
def site_clusters(meta):
    """Cluster index per run (cohort, held-out site) and the cohort stratum of each cluster."""
    key = meta.cohort.astype(str) + "/" + meta.fold.astype(str)
    names, cl = np.unique(key.values, return_inverse=True)
    strata = np.array([n.split("/")[0] for n in names])
    return cl, names, strata


def boot_counts(strata, B=2000, seed=1):
    """(B+1, n_clusters) multiplicities: row 0 = observed data (all ones), rows 1.. = stratified resamples."""
    rng = np.random.default_rng(seed)
    out = np.zeros((B + 1, strata.size))
    out[0] = 1
    for s in np.unique(strata):
        idx = np.where(strata == s)[0]
        draw = rng.integers(0, idx.size, size=(B, idx.size))
        for b in range(B):
            np.add.at(out[b + 1], idx[draw[b]], 1)
    return out


def rate(W, cl, mask, val):
    """Weighted mean of val over runs in mask, for every bootstrap row of cluster weights W (B+1, C)."""
    C = W.shape[1]
    num = np.bincount(cl[mask], weights=val[mask], minlength=C)
    den = np.bincount(cl[mask], minlength=C).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ num) / (W @ den)


def rate_curve(W, cl, mask, cv):
    """As `rate` for a curve per run (n_runs, G) -> (B+1, G)."""
    C = W.shape[1]
    num = np.zeros((C, cv.shape[1]))
    np.add.at(num, cl[mask], cv[mask])
    den = np.bincount(cl[mask], minlength=C).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W @ num) / (W @ den)[:, None]


def ci(x):
    """Observed value (row 0) and 95% percentile interval of the bootstrap rows."""
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = (np.percentile(b, [2.5, 97.5]) if b.size else (np.nan, np.nan))
    return float(x[0]), float(lo), float(hi)


def p_boot(diff):
    """Two-sided bootstrap p-value for H0: difference = 0 (percentile method, shifted to the null)."""
    b = diff[1:][np.isfinite(diff[1:])]
    if not b.size:
        return float("nan")
    return float(min(1.0, 2 * min(np.mean(b <= 0), np.mean(b >= 0)) + 1.0 / b.size))


def equiv_labels(pw_sat, pw_loc, ms=MS):
    """Number of labels with which local labels alone reach the power that the SAT reaches with m labels
    (log-linear interpolation of local power over m; inf if local labels never reach it within max(ms)).
    pw_sat, pw_loc: (B+1, len(ms)). Returns (B+1, len(ms))."""
    lm = np.log(np.asarray(ms, float))
    out = np.full(pw_sat.shape, np.nan)
    for b in range(pw_sat.shape[0]):
        y = np.maximum.accumulate(np.nan_to_num(pw_loc[b], nan=0.0))      # monotone in m
        for i in range(len(ms)):
            target = pw_sat[b, i]
            if not np.isfinite(target) or target < 0.05:      # no meaningful power to match
                continue
            if target > y[-1]:
                out[b, i] = np.inf
            elif target <= y[0]:
                out[b, i] = ms[0] if target == y[0] else np.exp(lm[0] - (lm[1] - lm[0]) * (y[0] - target) /
                                                                 max(y[1] - y[0], 1e-9))
            else:
                k = int(np.searchsorted(y, target))
                k = max(1, min(k, len(ms) - 1))
                x0, x1, y0, y1 = lm[k - 1], lm[k], y[k - 1], y[k]
                out[b, i] = np.exp(x0 + (x1 - x0) * (target - y0) / max(y1 - y0, 1e-9))
    return out


def ci_ratio(x):
    """Observed ratio and 95% interval (allowing inf)."""
    b = x[1:][~np.isnan(x[1:])]
    b = np.where(np.isinf(b), 1e9, b)
    lo, hi = (np.percentile(b, [2.5, 97.5]) if b.size else (np.nan, np.nan))
    lo, hi = (np.inf if v > 1e8 else v for v in (lo, hi))
    return float(x[0]), float(lo), float(hi)


def power_at_fa(fa_curve, pw_curve, f):
    """Power at the threshold where the false-acceptance curve first falls to <= f (curves decrease in q).
    fa_curve, pw_curve: (B+1, G)."""
    out = np.full(fa_curve.shape[0], np.nan)
    for b in range(fa_curve.shape[0]):
        ok = np.where(fa_curve[b] <= f)[0]
        if ok.size:
            out[b] = pw_curve[b, ok[0]]
    return out


def equivalence(W, cl, truth, nom, cv, sel, f=0.01):
    """{T: {mode: {m: (ratio m_local/m, lo, hi)}}}: how many labels local labels alone need, relative to the SAT's
    m, for the same power; mode 'nominal' (both rules at alpha = 0.05) or 'matched' (both at false acceptance f).
    A ratio of 2 means local labels alone need twice as many labels; inf: not reached with 400 labels."""
    out = {}
    for j, T in enumerate(TARGETS):
        bad, good = (truth < T) & sel, (truth >= T) & sel
        r = {}
        for mode in ("nominal", "matched"):
            ps, pl = [], []
            for i in range(len(MS)):
                if mode == "nominal":
                    ps.append(rate(W, cl, good, nom[:, i, j, 0]))
                    pl.append(rate(W, cl, good, nom[:, i, j, 2]))
                elif bad.sum() == 0:
                    ps.append(rate(W, cl, good, nom[:, i, j, 0]))
                    pl.append(rate(W, cl, good, nom[:, i, j, 2]))
                else:
                    for k, lst in ((0, ps), (2, pl)):
                        lst.append(power_at_fa(rate_curve(W, cl, bad, cv[:, i, j, k]),
                                               rate_curve(W, cl, good, cv[:, i, j, k]), f))
            eq = equiv_labels(np.stack(ps, 1), np.stack(pl, 1))
            r[mode] = {str(m): ci_ratio(eq[:, i] / m) for i, m in enumerate(MS)}
        out[str(T)] = r
    return out


# ============================================================================ report
def report(out_dir, tier, B=2000, seed=1):
    meta, D = load(out_dir, tier)
    cl, names, strata = site_clusters(meta)
    W = boot_counts(strata, B, seed)
    truth = meta.truth.values
    nom, cv = D["nominal"], D["curves"]
    res = dict(tier=tier, n_runs=int(len(meta)), n_sites=int(names.size), B=B, nominal={}, matched={},
               per_cohort={}, threshold={}, dev={})
    for j, T in enumerate(TARGETS):
        bad, good = truth < T, truth >= T
        # development prior alone
        a0 = meta[f"dev_acc_{T}"].values
        res["dev"][str(T)] = dict(far=ci(rate(W, cl, bad, a0)), power=ci(rate(W, cl, good, a0)),
                                  n_bad=int(bad.sum()), n_good=int(good.sum()))
        for i, m in enumerate(MS):
            key = f"{T}/{m}"
            r = {}
            for k, rule in enumerate(RULES):
                a = nom[:, i, j, k]
                r[rule] = dict(far=rate(W, cl, bad, a), power=rate(W, cl, good, a))
            out = {rule: dict(far=ci(v["far"]), power=ci(v["power"])) for rule, v in r.items()}
            dp = r["sat"]["power"] - r["local"]["power"]
            df = r["sat"]["far"] - r["local"]["far"]
            out["diff_sat_local"] = dict(power=ci(dp), power_p=p_boot(dp), far=ci(df), far_p=p_boot(df))
            res["nominal"][key] = out
            # matched false acceptance: each rule's threshold set so that its false acceptance is f
            mt = {}
            for f in (0.005, 0.01, 0.02):
                pw = {}
                for k, rule in enumerate(RULES):
                    fa_c = rate_curve(W, cl, bad, cv[:, i, j, k])
                    pw_c = rate_curve(W, cl, good, cv[:, i, j, k])
                    pw[rule] = power_at_fa(fa_c, pw_c, f)
                d = pw["sat"] - pw["local"]
                mt[str(f)] = {**{rule: ci(v) for rule, v in pw.items()}, "diff_sat_local": ci(d),
                              "diff_p": p_boot(d)}
            res["matched"][key] = mt
    # three-way decision: accept (P >= 0.95), reject (P <= 0.05, i.e. P(AUROC < T) >= 0.95), inconclusive
    rj = D["reject"]
    res["threeway"] = {}
    for j, T in enumerate(TARGETS):
        bad, good = truth < T, truth >= T
        for i, m in enumerate(MS):
            res["threeway"][f"{T}/{m}"] = {rule: dict(
                bad_reject=ci(rate(W, cl, bad, rj[:, i, j, k])), bad_accept=ci(rate(W, cl, bad, nom[:, i, j, k])),
                good_reject=ci(rate(W, cl, good, rj[:, i, j, k])), good_accept=ci(rate(W, cl, good, nom[:, i, j, k])))
                for k, rule in enumerate(RULES)}
    # sensitivity analysis: without MIDOG 2021 (its 150 images are also part of MIDOG++)
    sel = (meta.cohort != "midog21sn").values
    res["excl_midog21"] = {}
    for j, T in enumerate(TARGETS):
        bad, good = (truth < T) & sel, (truth >= T) & sel
        a0 = meta[f"dev_acc_{T}"].values
        res["excl_midog21"][f"{T}/0"] = dict(dev=dict(far=ci(rate(W, cl, bad, a0)), power=ci(rate(W, cl, good, a0))))
        for i, m in enumerate(MS):
            res["excl_midog21"][f"{T}/{m}"] = {rule: dict(far=ci(rate(W, cl, bad, nom[:, i, j, k])),
                                                          power=ci(rate(W, cl, good, nom[:, i, j, k])))
                                               for k, rule in enumerate(RULES)}
    res["equiv_excl_midog21"] = equivalence(W, cl, truth, nom, cv, sel)
    # label equivalence: labels that local labels alone need for the SAT's power at m (nominal and matched FA 1%)
    res["equiv"] = equivalence(W, cl, truth, nom, cv, np.ones(len(meta), bool))
    # per cohort (nominal rules), with the same site bootstrap restricted to the cohort
    for c in COHORTS:
        sel = (meta.cohort == c).values
        if not sel.any():
            continue
        rc = {}
        for j, T in enumerate(TARGETS):
            bad, good = (truth < T) & sel, (truth >= T) & sel
            for i, m in enumerate(MS):
                rr = {}
                for k, rule in enumerate(RULES):
                    a = nom[:, i, j, k]
                    rr[rule] = dict(far=ci(rate(W, cl, bad, a)), power=ci(rate(W, cl, good, a)))
                pw = {}
                for k, rule in ((0, "sat"), (2, "local")):
                    fa_c = rate_curve(W, cl, bad, cv[:, i, j, k])
                    pw_c = rate_curve(W, cl, good, cv[:, i, j, k])
                    pw[rule] = power_at_fa(fa_c, pw_c, 0.01) if bad.any() else rate(W, cl, good, nom[:, i, j, k])
                rr["matched_0.01"] = {rule: ci(v) for rule, v in pw.items()}
                rr["n_bad"], rr["n_good"] = int(bad.sum()), int(good.sum())
                rc[f"{T}/{m}"] = rr
        rc["equiv"] = equivalence(W, cl, truth, nom, cv, sel)
        res["per_cohort"][c] = rc
    # threshold metrics (sensitivity / specificity at 0.5)
    th = D["thr"]
    for name, col, (ks, kl) in (("sens", "sens", (0, 1)), ("spec", "spec", (2, 3))):
        tv = meta[col].values
        for j, T in enumerate(TARGETS):
            bad, good = tv < T, tv >= T
            for i, m in enumerate(MS):
                rs, rl = th[:, i, j, ks], th[:, i, j, kl]
                res["threshold"][f"{name}/{T}/{m}"] = dict(
                    sat=dict(far=ci(rate(W, cl, bad, rs)), power=ci(rate(W, cl, good, rs))),
                    local=dict(far=ci(rate(W, cl, bad, rl)), power=ci(rate(W, cl, good, rl))),
                    n_bad=int(bad.sum()), n_good=int(good.sum()))
    # how far apart sensitivity and specificity at 0.5 are between the sites of one method
    spread = []
    for (c, arm), g in meta.groupby(["cohort", "arm"]):
        s = g.groupby("fold")[["sens", "spec", "truth"]].mean()
        spread.append(dict(cohort=c, arm=arm, sens_min=s.sens.min(), sens_max=s.sens.max(), spec_min=s.spec.min(),
                           spec_max=s.spec.max(), auc_min=s.truth.min(), auc_max=s.truth.max()))
    import pandas as pd
    sp = pd.DataFrame(spread)
    sp.to_csv(os.path.join(out_dir, f"threshold_spread_{tier}.csv"), index=False)
    res["threshold_spread"] = dict(
        median_sens_range=float((sp.sens_max - sp.sens_min).median()),
        median_spec_range=float((sp.spec_max - sp.spec_min).median()),
        median_auc_range=float((sp.auc_max - sp.auc_min).median()))
    json.dump(res, open(os.path.join(out_dir, f"report_{tier}.json"), "w"), indent=1)
    return res


# ============================================================================ prevalence
def prevalence(snap, tier, out_dir, n_priors=150, T=0.85, margin=0.02, seed=0, pis=(0.1, 0.2, 0.3, 0.5),
               ms=(50, 100, 200, 400), draws_=200):
    """Planner prediction vs observed acceptance when local samples have prevalence pi (stratified sampling from
    the site's test patches), on the same random priors as the published planner check; also false acceptance
    of the decision rule at each prevalence."""
    import pandas as pd
    rows = pd.read_csv(os.path.join(REPO, "results", "site_acceptance", f"sat_rows_{tier}.csv"))
    rng = np.random.default_rng(seed)
    keys = rows[rows.method == "eb"][["cohort", "arm", "fold"]].drop_duplicates().values.tolist()
    rng.shuffle(keys)             # same order as site_acceptance.plan_check
    keys = keys[:n_priors]
    cache = {}
    out, planned = [], []
    for cohort, arm, fold in keys:
        if cohort not in cache:
            cache[cohort] = runs_of(snap, tier, cohort)
        runs = cache[cohort][arm]
        folds = sorted({f for f, _ in runs})
        seeds = sorted({s for _, s in runs})
        prior = dev_prior({k: v[0] for k, v in runs.items()}, folds, seeds, fold)
        for pi in pis:
            m_plan, curve_ = SA.labels_needed(prior, T, margin=margin, power=0.8, prevalence=pi,
                                              ms=(25, 50, 100, 200, 400, 800, 1600), sims=2000,
                                              seed=int(rng.integers(1 << 30)))
            _, pred = SA.labels_needed(prior, T, margin=margin, power=2.0, prevalence=pi, ms=ms, sims=2000,
                                       seed=int(rng.integers(1 << 30)))
            planned.append(dict(cohort=cohort, arm=arm, fold=fold, pi=pi, m_planned=m_plan if m_plan else np.nan))
            for s in seeds:
                auc, _, _, y, p = runs[(fold, s)]
                pos, neg = np.where(y)[0], np.where(~y)[0]
                r2 = SA._run_rng(seed + 7, tier, cohort, arm, fold, s, pi)
                for m in ms:
                    n1 = max(1, int(round(m * pi)))
                    n0 = m - n1
                    if n1 > pos.size or n0 > neg.size:
                        continue
                    idx = np.stack([np.concatenate([r2.choice(pos, n1, replace=False), r2.choice(neg, n0, replace=False)])
                                    for _ in range(draws_)])
                    z, v, _, _ = SA.local_estimate(y[idx], p[idx])
                    ok = np.isfinite(z)
                    acc = SA.accept(SA.posterior(prior, z[ok], v[ok]), T)
                    loc = expit(z[ok] - Q_NOM * np.sqrt(v[ok])) >= T
                    out.append(dict(cohort=cohort, arm=arm, fold=fold, seed=s, pi=pi, m=m, truth=auc,
                                    acc=float(acc.mean()), acc_local=float(loc.mean()), predicted=pred.get(m, np.nan)))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(out_dir, f"prevalence_{tier}.csv"), index=False)
    pl = pd.DataFrame(planned)
    pl.to_csv(os.path.join(out_dir, f"prevalence_planned_{tier}.csv"), index=False)
    summ = {}
    for pi in pis:
        for m in ms:
            g = df[(df.pi == pi) & (df.m == m)]
            gg = g[g.truth >= T + margin]
            # planner prediction is per prior; compare with the observed acceptance of good runs of that prior
            per = gg.groupby(["cohort", "arm", "fold"]).agg(pred=("predicted", "first"), obs=("acc", "mean"))
            bad = g[g.truth < T]
            summ[f"{pi}/{m}"] = dict(predicted=float(per.pred.mean()), observed=float(per.obs.mean()),
                                     n_priors=int(len(per)), far=float(bad.acc.mean()) if len(bad) else None,
                                     far_local=float(bad.acc_local.mean()) if len(bad) else None,
                                     power_local=float(gg.acc_local.mean()), n_bad=int(len(bad)))
        mp = pl[pl.pi == pi].m_planned
        summ[f"{pi}/planned"] = dict(median=float(mp.median()), share_unreachable=float(mp.isna().mean()))
    json.dump(summ, open(os.path.join(out_dir, f"prevalence_{tier}.json"), "w"), indent=1)
    return summ


# ============================================================================ slide-level sampling
def test_groups(cache_root, tier, cohort, fold, wilds_meta=None):
    """Slide / image id of every test patch of a main fold (row order of the cache = row order of the saved
    predictions), and the cached test labels for the alignment check. Camelyon17: WILDS slide (patient x node)
    from metadata.csv at the cached row ids; canine: slide; MIDOG: image."""
    d = C_fold_dir(cache_root, tier, cohort, fold)
    g = np.load(os.path.join(d, "got.npy"))
    y = np.load(os.path.join(d, "yot.npy"))
    if cohort.startswith("c17"):
        import pandas as pd
        rows = np.load(os.path.join(d, "rows.npz"))["rows_ot"].astype(np.int64)
        meta = pd.read_csv(wilds_meta, usecols=[0, 1, 6])
        meta.columns = ["row", "patient", "slide"]
        assert np.array_equal(meta.patient.to_numpy(np.int64)[rows], g.astype(np.int64))
        g = meta.slide.to_numpy(np.int64)[rows]
    return g, y


def C_fold_dir(cache_root, tier, cohort, fold):
    return os.path.join(cache_root, f"cache{ {'C': 64, 'S': 96}[tier]}", cohort, f"fold{fold}")


def auc_clustered(y, p, g):
    """AUROC with the Hanley-McNeil and the clustered (Obuchowski 1997) variance; see
    site_acceptance.auc_variance_clustered. Returns (auc_cc, var_hm, var_cluster, n_clusters)."""
    return SA.auc_variance_clustered(y, p, g)


def post_cdf(post, x):
    """Posterior CDF at x (one value per draw, shape (draws,))."""
    x = np.asarray(x, float).reshape(-1, 1)
    return (post["w"] * stats.norm.cdf((x - post["mean"]) / post["sd"])).sum(1)


def _ucounts(p, y):
    """Per-patch Mann-Whitney counts over the whole site: c[i] = #negatives below positive i (+ties/2),
    d[j] = #positives above negative j (+ties/2)."""
    pos, neg = p[y], p[~y]
    sn, sp_ = np.sort(neg), np.sort(pos)
    c = np.zeros(p.size)
    lo, hi = np.searchsorted(sn, pos, "left"), np.searchsorted(sn, pos, "right")
    c[y] = lo + 0.5 * (hi - lo)
    lo, hi = np.searchsorted(sp_, neg, "left"), np.searchsorted(sp_, neg, "right")
    c[~y] = (pos.size - hi) + 0.5 * (hi - lo)
    return c


def _slide_u(p, y, g, slides):
    """U[k, l] = sum over positives of slide k and negatives of slide l of psi; n1[k], n0[k]."""
    K = slides.size
    U = np.zeros((K, K))
    pos = [np.sort(p[(g == sl) & y]) for sl in slides]
    neg = [np.sort(p[(g == sl) & ~y]) for sl in slides]
    for l in range(K):
        if not neg[l].size:
            continue
        for k in range(K):
            if not pos[k].size:
                continue
            lo, hi = np.searchsorted(neg[l], pos[k], "left"), np.searchsorted(neg[l], pos[k], "right")
            U[k, l] = np.sum(lo + 0.5 * (hi - lo))
    return U, np.array([x.size for x in pos], float), np.array([x.size for x in neg], float)


def clustered(snap, tier, cohorts, out_dir, cache_root, wilds_meta, gs=(3, 5, 10), ms=(50, 100, 200, 400),
              draws_=200, seed=0):
    """Local labels from g randomly chosen slides (m patches drawn at random from the pooled patches of those
    slides) instead of m random patches of the whole site. For every draw: SAT and local labels alone with the
    Hanley-McNeil variance (as published) and with the clustered variance (max of clustered and HM, so never
    narrower), judged against (i) the full-site AUROC and (ii) a disjoint reference: the AUROC on the slides that
    were not sampled (slide designs) or on the patches that were not sampled (random-patch design)."""
    import pandas as pd
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t0 = time.time()
    for cohort in cohorts:
        R = runs_of(snap, tier, cohort)
        groups = {}
        for arm, runs in R.items():
            folds = sorted({f for f, _ in runs})
            seeds = sorted({s for _, s in runs})
            for t in folds:
                if t not in groups:
                    groups[t] = test_groups(cache_root, tier, cohort, t, wilds_meta)
                g, ycache = groups[t]
                prior = dev_prior({k: v[0] for k, v in runs.items()}, folds, seeds, t)
                slides = np.unique(g)
                sidx = np.searchsorted(slides, g)
                by_slide = [np.where(sidx == k)[0] for k in range(slides.size)]
                for s in seeds:
                    auc, _, _, y, p = runs[(t, s)]
                    assert np.array_equal(y, ycache.astype(bool)), (cohort, arm, t, s, "row order mismatch")
                    rng = SA._run_rng(seed + 11, tier, cohort, arm, t, s)
                    cnt = _ucounts(p, y)
                    N1, N0 = float(y.sum()), float((~y).sum())
                    U_all = cnt[y].sum()
                    U, n1k, n0k = _slide_u(p, y, sidx, np.arange(slides.size))
                    for design in ["patch"] + [f"slide{gg}" for gg in gs]:
                        gg = None if design == "patch" else int(design[5:])
                        if gg is not None and gg >= slides.size:
                            continue
                        for m in ms:
                            A, VH, VC, REF, NCL = [], [], [], [], []
                            n_skip = 0
                            for _ in range(draws_):
                                if gg is None:
                                    idx = rng.choice(y.size, size=m, replace=False)
                                    yi = y[idx]
                                    m1, m0 = yi.sum(), (~yi).sum()
                                    if m1 == 0 or m0 == 0:
                                        n_skip += 1
                                        continue
                                    pi_, pp, pn = p[idx], p[idx][yi], p[idx][~yi]
                                    inner = np.sum((pp[:, None] > pn[None, :]) + 0.5 * (pp[:, None] == pn[None, :]))
                                    u_ref = U_all - cnt[idx][yi].sum() - cnt[idx][~yi].sum() + inner
                                    ref = u_ref / ((N1 - m1) * (N0 - m0))
                                else:
                                    ks = rng.choice(slides.size, size=gg, replace=False)
                                    pool = np.concatenate([by_slide[k] for k in ks])
                                    idx = rng.choice(pool, size=min(m, pool.size), replace=False)
                                    yi = y[idx]
                                    rest = np.ones(slides.size, bool)
                                    rest[ks] = False
                                    r1, r0 = n1k[rest].sum(), n0k[rest].sum()
                                    if yi.all() or (~yi).all() or r1 == 0 or r0 == 0:
                                        n_skip += 1
                                        continue
                                    ref = U[np.ix_(rest, rest)].sum() / (r1 * r0)
                                a, vh, vc, I = auc_clustered(yi, p[idx], sidx[idx])
                                A.append(a)
                                VH.append(vh)
                                VC.append(vh if not np.isfinite(vc) else max(vc, vh))
                                REF.append(ref)
                                NCL.append(I)
                            nd = len(A)
                            base = dict(tier=tier, cohort=cohort, arm=arm, fold=t, seed=s, design=design, m=m,
                                        truth=auc, n_draws=nd, n_skip=n_skip, n_slides_site=int(slides.size))
                            if nd == 0:
                                rows.append(base)
                                continue
                            A, REF = np.array(A), np.array(REF)
                            z = logit(A)
                            r = dict(base, ref_mean=float(REF.mean()), mean_clusters=float(np.mean(NCL)))
                            tz = logit(np.clip(auc, 1e-6, 1 - 1e-6))
                            # small-sample correction for few clusters: inflate the clustered variance by
                            # (t_{0.95, I-1} / z_{0.95})^2, I = number of slides in the sample
                            NC = np.maximum(np.array(NCL, float), 2)
                            VT = np.array(VC) * (stats.t.ppf(0.95, NC - 1) / Q_NOM) ** 2
                            for name, V in (("hm", np.array(VH)), ("cl", np.array(VC)), ("clt", VT)):
                                vv = V / (A * (1 - A)) ** 2
                                post = SA.posterior(prior, z, vv)
                                F = post_cdf(post, np.full(nd, tz))
                                r[f"cover90_{name}"] = float(np.mean((F >= 0.05) & (F <= 0.95)))
                                for T in TARGETS:
                                    for kind, q in (("sat", q_above(post, logit(T))), ("loc", (z - logit(T)) / np.sqrt(vv))):
                                        key = f"{name}_{kind}"
                                        acc = q >= Q_NOM
                                        r[f"{key}_acc_{T}"] = float(acc.mean())
                                        badr, goodr = REF < T, REF >= T
                                        r[f"{key}_fa_ref_{T}"] = float(acc[badr].mean()) if badr.any() else np.nan
                                        r[f"{key}_nbad_ref_{T}"] = int(badr.sum())
                                        r[f"{key}_pw_ref_{T}"] = float(acc[goodr].mean()) if goodr.any() else np.nan
                                        r[f"{key}_ngood_ref_{T}"] = int(goodr.sum())
                            rows.append(r)
            print(f"[{tier}/{cohort}/{arm}] {len(rows)} rows {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, f"clustered_{tier}.csv"), index=False)
    return df


def clustered_report(out_dir, tier, B=2000, seed=1):
    """Operating characteristics of the slide-level designs with site-cluster bootstrap intervals."""
    import pandas as pd
    df = pd.read_csv(os.path.join(out_dir, f"clustered_{tier}.csv"))
    df = df[df.n_draws > 0]
    out = {}
    for (design, m), g in df.groupby(["design", "m"]):
        g = g.reset_index(drop=True)
        cl, names, strata = site_clusters(g)
        W = boot_counts(strata, B, seed)
        r = dict(n_runs=int(len(g)), skip_rate=float(g.n_skip.sum() / (g.n_skip.sum() + g.n_draws.sum())),
                 mean_clusters=float(g.mean_clusters.mean()), cover90_hm=float(g.cover90_hm.mean()),
                 cover90_cl=float(g.cover90_cl.mean()),
                 cover90_clt=float(g.cover90_clt.mean()) if "cover90_clt" in g else float("nan"))
        for T in TARGETS:
            bad, good = (g.truth < T).values, (g.truth >= T).values
            for key in ("hm_sat", "cl_sat", "clt_sat", "hm_loc", "cl_loc", "clt_loc"):
                if f"{key}_acc_{T}" not in g:
                    continue
                a = g[f"{key}_acc_{T}"].values
                # full-site truth
                r[f"{key}/{T}/far"] = ci(rate(W, cl, bad, a))
                r[f"{key}/{T}/power"] = ci(rate(W, cl, good, a))
                # disjoint reference truth (per draw): weight every run by its number of bad / good draws
                fa = np.nan_to_num(g[f"{key}_fa_ref_{T}"].values) * g[f"{key}_nbad_ref_{T}"].values
                nb = g[f"{key}_nbad_ref_{T}"].values.astype(float)
                pw = np.nan_to_num(g[f"{key}_pw_ref_{T}"].values) * g[f"{key}_ngood_ref_{T}"].values
                ng = g[f"{key}_ngood_ref_{T}"].values.astype(float)
                C_ = W.shape[1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    r[f"{key}/{T}/far_ref"] = ci((W @ np.bincount(cl, fa, C_)) / (W @ np.bincount(cl, nb, C_)))
                    r[f"{key}/{T}/power_ref"] = ci((W @ np.bincount(cl, pw, C_)) / (W @ np.bincount(cl, ng, C_)))
        out[f"{design}/{m}"] = r
    json.dump(out, open(os.path.join(out_dir, f"clustered_report_{tier}.json"), "w"), indent=1)
    return out


# ============================================================================ rescue
def rescue(snap, tier, out_dir, targets=TARGETS):
    """Sites that fail: does BN-adapt (no labels) or the best other method reach the target there?
    Also: how often a two-sided version of the test positively REJECTS a bad site."""
    import pandas as pd
    rec = []
    for f in glob.glob(os.path.join(snap, "runs", tier, "*", "fold*", "*__s*.json")):
        r = json.load(open(f))
        if r.get("phase") != "final":
            continue
        if r["arm"].startswith("probe_") and r["arm"] not in MAIN_PROBES:
            continue
        bn = (r.get("tta") or {}).get("bnadapt")
        rec.append(dict(cohort=r["cohort"], arm=r["arm"], fold=int(r["fold"]), seed=int(r["seed"]),
                        auc=r["test_at"]["id"]["auroc"], bn=(bn or {}).get("auroc")))
    df = pd.DataFrame(rec)
    out = {}
    for T in targets:
        erm = df[df.arm == "erm"]
        fail = erm[erm.auc < T]
        res = dict(n_fail_erm=int(len(fail)), n_erm=int(len(erm)),
                   bn_rescued=float((fail.bn >= T).mean()) if len(fail) else None)
        # for every (cohort, site) where ERM fails on average: share of the other methods (seed mean) above T
        site = df.groupby(["cohort", "fold", "arm"]).auc.mean().reset_index()
        e = site[site.arm == "erm"].set_index(["cohort", "fold"]).auc
        bad_sites = e[e < T].index
        alt = []
        for c, t in bad_sites:
            g = site[(site.cohort == c) & (site.fold == t) & (site.arm != "erm")]
            alt.append(dict(cohort=c, fold=int(t), erm=float(e[(c, t)]), best_arm=g.loc[g.auc.idxmax(), "arm"],
                            best=float(g.auc.max()), share_above=float((g.auc >= T).mean())))
        res["sites_where_erm_fails"] = alt
        out[str(T)] = res
    json.dump(out, open(os.path.join(out_dir, f"rescue_{tier}.json"), "w"), indent=1)
    return out


# ============================================================================ LaTeX tables
def _pc(x, d=1):
    """'v (lo-hi)' in percent."""
    return f"{100 * x[0]:.{d}f} ({100 * x[1]:.{d}f}--{100 * x[2]:.{d}f})"


def _pc0(x):
    return f"{100 * x[0]:.0f} ({100 * x[1]:.0f}--{100 * x[2]:.0f})"


def _ratio(x):
    if x[0] != x[0]:
        return "n/a"

    def f(v):
        return "$>$16" if not np.isfinite(v) else f"{v:.2f}"
    return f"{f(x[0])} ({f(x[1])}--{f(x[2])})"


HEAD = "% generated by src/sat_revision.py tables ({src})\n"


def tables(out_dir, tab_dir, tier="S"):
    """LaTeX tables of the revision analyses (standard tier unless stated)."""
    import pandas as pd
    os.makedirs(tab_dir, exist_ok=True)
    r = json.load(open(os.path.join(out_dir, f"report_{tier}.json")))
    rows_f = os.path.join(REPO, "results", "site_acceptance", f"sat_rows_{tier}.csv")
    rows = pd.read_csv(rows_f) if os.path.exists(rows_f) else None
    # (1) operating characteristics with site-bootstrap intervals (replaces Table 2)
    L = []
    for meth, lab in (("dev", "Development prior only"), ("sat", "Site acceptance test"),
                      ("local", "Local labels only")):
        mm = [0] if meth == "dev" else list(MS)
        for k, m in enumerate(mm):
            cells = [lab if k == 0 else "", str(m)]
            for T in TARGETS:
                if meth == "dev":
                    d = r["dev"][str(T)]
                else:
                    d = r["nominal"][f"{T}/{m}"][meth]
                cells += [_pc(d["far"]), _pc0(d["power"])]
            if rows is not None and meth != "dev":
                g = rows[(rows.method == {"sat": "eb", "local": "local"}[meth]) & (rows.m == m)]
                cells += [f"{g.abs_err.mean():.3f}", f"{100 * g.cover90.mean():.0f}"]
            else:
                cells += ["--", "--"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    head1 = " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$T={T:.2f}$}}" for T in TARGETS) + r" & & \\"
    cm = "".join(f"\\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}" for i in range(3))
    head2 = r"Rule & $m$ & " + " & ".join(["FA (\\%)", "power (\\%)"] * 3) + r" & MAE & cover. (\%) \\"
    open(os.path.join(tab_dir, f"tab_sat_{tier}.tex"), "w").write(
        HEAD.format(src=f"report_{tier}.json, sat_rows_{tier}.csv") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrr@{}}\n\\toprule\n" + head1 + "\n" + cm + "\n" +
        head2 + "\n\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")
    # (2) paired comparison and matched false acceptance
    L = []
    for T in TARGETS:
        for i, m in enumerate(MS):
            n = r["nominal"][f"{T}/{m}"]["diff_sat_local"]
            mt = r["matched"][f"{T}/{m}"]["0.01"]
            pp = lambda p: "$<$0.001" if p < 0.001 else f"{p:.3f}"   # noqa: E731
            cells = [f"{T:.2f}" if i == 0 else "", str(m),
                     f"{100 * n['power'][0]:+.1f} ({100 * n['power'][1]:+.1f}, {100 * n['power'][2]:+.1f})", pp(n["power_p"]),
                     f"{100 * n['far'][0]:+.1f} ({100 * n['far'][1]:+.1f}, {100 * n['far'][2]:+.1f})", pp(n["far_p"]),
                     f"{100 * mt['sat'][0]:.0f}", f"{100 * mt['local'][0]:.0f}",
                     f"{100 * mt['diff_sat_local'][0]:+.1f} ({100 * mt['diff_sat_local'][1]:+.1f}, {100 * mt['diff_sat_local'][2]:+.1f})",
                     pp(mt["diff_p"]),
                     _ratio(r["equiv"][str(T)]["nominal"][str(m)]) if m in (50, 100, 200) else "--",
                     _ratio(r["equiv"][str(T)]["matched"][str(m)]) if m in (50, 100, 200) else "--"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    open(os.path.join(tab_dir, f"tab_sat_compare_{tier}.tex"), "w").write(
        HEAD.format(src=f"report_{tier}.json") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrrr@{}}\n\\toprule\n"
        r" & & \multicolumn{4}{c}{Nominal rules: test $-$ local labels only} & \multicolumn{4}{c}{Matched false acceptance (1\%)} & \multicolumn{2}{c}{Label ratio} \\" "\n"
        r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}\cmidrule(lr){11-12}" "\n"
        r"$T$ & $m$ & $\Delta$power (pp) & $p$ & $\Delta$FA (pp) & $p$ & test & local & $\Delta$power (pp) & $p$ & nominal & matched \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")
    # (3) label ratio by cohort (m = 100)
    L = []
    for c in COHORTS:
        e = r["per_cohort"][c]["equiv"]
        cells = [COHORT_TEX[c]]
        for T in TARGETS:
            for mode in ("nominal", "matched"):
                cells.append(_ratio(e[str(T)][mode]["100"]))
        L.append(" & ".join(cells) + r" \\")
    for lab, e in (("All four", r["equiv"]), ("Without MIDOG 2021", r["equiv_excl_midog21"])):
        cells = [lab] + [_ratio(e[str(T)][mode]["100"]) for T in TARGETS for mode in ("nominal", "matched")]
        L.append(" & ".join(cells) + r" \\")
    L.insert(4, r"\addlinespace[2pt]")
    open(os.path.join(tab_dir, f"tab_sat_ratio_{tier}.tex"), "w").write(
        HEAD.format(src=f"report_{tier}.json") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}\n\\toprule\n"
        " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$T={T:.2f}$}}" for T in TARGETS) + r" \\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" "\n"
        r"Cohort & nominal & matched & nominal & matched & nominal & matched \\" "\n"
        "\\midrule\n" + "\n".join(L) + "\n\\bottomrule\n\\end{tabular*}\n")
    # (4) threshold-dependent metrics
    L = []
    for name, lab in (("sens", "Sensitivity"), ("spec", "Specificity")):
        for j, T in enumerate(TARGETS):
            for i, m in enumerate((50, 100, 200, 400)):
                t = r["threshold"][f"{name}/{T}/{m}"]
                cells = [lab if (j == 0 and i == 0) else "", f"{T:.2f}" if i == 0 else "", str(m),
                         f"{t['n_bad']}" if i == 0 else "",
                         _pc(t["sat"]["far"]), _pc0(t["sat"]["power"]), _pc(t["local"]["far"]), _pc0(t["local"]["power"])]
                L.append(" & ".join(cells) + r" \\")
            L.append(r"\addlinespace[1pt]")
        L.append(r"\addlinespace[3pt]")
    sp = r["threshold_spread"]
    open(os.path.join(tab_dir, f"tab_sat_threshold_{tier}.tex"), "w").write(
        HEAD.format(src=f"report_{tier}.json; median range over sites of one method: sensitivity "
                        f"{sp['median_sens_range']:.3f}, specificity {sp['median_spec_range']:.3f}, AUROC {sp['median_auc_range']:.3f}") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\n\\toprule\n"
        r" & & & & \multicolumn{2}{c}{Site acceptance test} & \multicolumn{2}{c}{Local labels only} \\" "\n"
        r"\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
        r"Metric at 0.5 & $T$ & $m$ & bad & FA (\%) & power (\%) & FA (\%) & power (\%) \\" "\n"
        "\\midrule\n" + "\n".join(L[:-2]) + "\n\\bottomrule\n\\end{tabular*}\n")
    # (5) prevalence of the local sample
    pf = os.path.join(out_dir, f"prevalence_{tier}.json")
    if os.path.exists(pf):
        pv = json.load(open(pf))
        L = []
        for pi in (0.1, 0.2, 0.3, 0.5):
            for i, m in enumerate((50, 100, 200, 400)):
                d = pv[f"{pi}/{m}"]
                plan = pv[f"{pi}/planned"]
                cells = [f"{pi:.1f}" if i == 0 else "", str(m), f"{100 * d['predicted']:.0f}", f"{100 * d['observed']:.0f}",
                         f"{100 * d['power_local']:.0f}", f"{100 * d['far']:.1f}", f"{100 * d['far_local']:.1f}",
                         (f"{plan['median']:.0f} ({100 * plan['share_unreachable']:.0f}\\%)" if i == 0 else "")]
                L.append(" & ".join(cells) + r" \\")
            L.append(r"\addlinespace[2pt]")
        open(os.path.join(tab_dir, f"tab_sat_prevalence_{tier}.tex"), "w").write(
            HEAD.format(src=f"prevalence_{tier}.json") +
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\n\\toprule\n"
            r" & & \multicolumn{3}{c}{Acceptance of good sites (\%)} & \multicolumn{2}{c}{False acceptance (\%)} & \\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}" "\n"
            r"Prevalence & $m$ & planner & test & local only & test & local only & planned $m$ (unreachable) \\" "\n"
            "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")
    # (6) three-way decisions
    L = []
    for T in TARGETS:
        for i, m in enumerate((50, 100, 200)):
            d = r["threeway"][f"{T}/{m}"]["sat"]
            inc = 1 - d["bad_accept"][0] - d["bad_reject"][0]
            cells = [f"{T:.2f}" if i == 0 else "", str(m), f"{100 * d['bad_accept'][0]:.1f}", f"{100 * d['bad_reject'][0]:.0f}",
                     f"{100 * inc:.0f}", f"{100 * d['good_accept'][0]:.0f}", f"{100 * d['good_reject'][0]:.1f}",
                     f"{100 * (1 - d['good_accept'][0] - d['good_reject'][0]):.0f}"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    open(os.path.join(tab_dir, f"tab_sat_threeway_{tier}.tex"), "w").write(
        HEAD.format(src=f"report_{tier}.json") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\n\\toprule\n"
        r" & & \multicolumn{3}{c}{Bad sites (\%)} & \multicolumn{3}{c}{Good sites (\%)} \\" "\n"
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}" "\n"
        r"$T$ & $m$ & accepted & rejected & inconclusive & accepted & rejected & inconclusive \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")
    print("wrote tables to", tab_dir)


def clustered_table(out_dir, tab_dir, tier="S", targets=(0.80, 0.85)):
    """Slide-level sampling: false acceptance with the Hanley-McNeil and the corrected clustered variance (full-site
    truth and disjoint reference), power of the test and of local labels alone, and coverage."""
    r = json.load(open(os.path.join(out_dir, f"clustered_report_{tier}.json")))
    designs = [("patch", "random patches"), ("slide10", "10 slides"), ("slide5", "5 slides"), ("slide3", "3 slides")]
    L = []
    for T in targets:
        for d, lab in designs:
            for i, m in enumerate((50, 100, 200)):
                k = f"{d}/{m}"
                if k not in r:
                    continue
                x = r[k]
                cells = [f"{T:.2f}" if (d == "patch" and i == 0) else "", lab if i == 0 else "", str(m),
                         _pc(x[f"hm_sat/{T}/far"]), _pc(x[f"clt_sat/{T}/far"]), _pc(x[f"clt_sat/{T}/far_ref"]),
                         _pc0(x[f"clt_sat/{T}/power"]), _pc0(x[f"clt_loc/{T}/power"]),
                         f"{100 * x['cover90_hm']:.0f} / {100 * x['cover90_clt']:.0f}"]
                L.append(" & ".join(cells) + r" \\")
            L.append(r"\addlinespace[1pt]")
        L.append(r"\addlinespace[3pt]")
    open(os.path.join(tab_dir, f"tab_sat_clustered_{tier}.tex"), "w").write(
        HEAD.format(src=f"clustered_report_{tier}.json") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}\n\\toprule\n"
        r" & & & \multicolumn{3}{c}{False acceptance of the test (\%)} & \multicolumn{2}{c}{Power, corrected (\%)} & \\" "\n"
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-8}" "\n"
        r"$T$ & Labels from & $m$ & HM & corrected & corrected, disjoint & test & local only & cover. HM / corr. (\%) \\" "\n"
        "\\midrule\n" + "\n".join(L[:-2]) + "\n\\bottomrule\n\\end{tabular*}\n")


def clustered_cohort_table(out_dir, tab_dir, tier="S", T=0.80, m=100):
    """Per cohort: false acceptance of the test (Hanley-McNeil and corrected clustered variance; full-site truth and
    disjoint reference) and coverage, for each sampling design, at target T and m labels."""
    import pandas as pd
    df = pd.read_csv(os.path.join(out_dir, f"clustered_{tier}.csv"))
    df = df[(df.n_draws > 0) & (df.m == m)]
    lab = {"patch": "random patches", "slide10": "10 slides", "slide5": "5 slides", "slide3": "3 slides"}
    L = []
    for c in COHORTS:
        g0 = df[df.cohort == c]
        if g0.empty:
            continue
        first = True
        for d in ("patch", "slide10", "slide5", "slide3"):
            g = g0[g0.design == d]
            if g.empty:
                continue
            bad = g.truth < T
            fa = lambda col: g.loc[bad, col].mean() if bad.any() else float("nan")   # noqa: E731
            nb = g[f"clt_sat_nbad_ref_{T}"].sum()
            far = (g[f"clt_sat_fa_ref_{T}"].fillna(0) * g[f"clt_sat_nbad_ref_{T}"]).sum() / max(nb, 1)
            cells = [COHORT_TEX[c] if first else "", f"{g.n_slides_site.mean():.0f}" if first else "", lab[d],
                     str(int(bad.sum())), f"{100 * fa(f'hm_sat_acc_{T}'):.1f}", f"{100 * fa(f'clt_sat_acc_{T}'):.1f}",
                     f"{100 * far:.1f}", f"{100 * g.cover90_hm.mean():.0f} / {100 * g.cover90_clt.mean():.0f}"]
            L.append(" & ".join(cells) + r" \\")
            first = False
        L.append(r"\addlinespace[2pt]")
    open(os.path.join(tab_dir, f"tab_sat_clustered_cohort_{tier}.tex"), "w").write(
        HEAD.format(src=f"clustered_{tier}.csv; T = {T}, m = {m}") +
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrlrrrrr@{}}\n\\toprule\n"
        r" & & & & \multicolumn{3}{c}{False acceptance of the test (\%)} & \\" "\n"
        r"\cmidrule(lr){5-7}" "\n"
        r"Cohort & slides per site & labels from & bad runs & HM & corrected & corrected, disjoint & cover. HM / corr. (\%) \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("draws", "report", "prevalence", "rescue", "clustered", "clustered_report", "tables"):
        p = sub.add_parser(name)
        p.add_argument("--tier", default="S", choices=["C", "S"])
        p.add_argument("--snap", default=os.path.join(os.environ.get("HISTOPATH_DATA", "data"), "v2",
                                                      "snap_final2_20261005"))
        p.add_argument("--out", default=os.path.join(REPO, "results", "sat_revision"))
        p.add_argument("--cohorts", nargs="+", default=list(COHORTS))
        p.add_argument("--B", type=int, default=2000)
        p.add_argument("--all_probes", action="store_true", help="include every probe arm (recent foundation models)")
        p.add_argument("--cache_root", default=os.path.join(os.environ.get("HISTOPATH_DATA", "data"), "v2"))
        p.add_argument("--wilds_meta", default=os.path.join(os.environ.get("HISTOPATH_DATA", "data"), "wilds",
                                                            "camelyon17_v1.0", "metadata.csv"))
    a = ap.parse_args()
    global ALL_PROBES
    ALL_PROBES = a.all_probes
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "draws":
        draws(a.snap, a.tier, a.cohorts, a.out)
    elif a.cmd == "report":
        r = report(a.out, a.tier, B=a.B)
        print(json.dumps({k: r["nominal"][k] for k in ("0.8/50", "0.8/100", "0.85/100")}, indent=1)[:4000])
    elif a.cmd == "prevalence":
        print(json.dumps(prevalence(a.snap, a.tier, a.out), indent=1))
    elif a.cmd == "tables":
        tables(a.out, os.path.join(REPO, "outputs", "tables"), a.tier)
    elif a.cmd == "clustered":
        clustered(a.snap, a.tier, a.cohorts, a.out, a.cache_root, a.wilds_meta)
    elif a.cmd == "clustered_report":
        clustered_report(a.out, a.tier, B=a.B)
        clustered_table(a.out, os.path.join(REPO, "outputs", "tables"), a.tier)
        clustered_cohort_table(a.out, os.path.join(REPO, "outputs", "tables"), a.tier)
    elif a.cmd == "rescue":
        print(json.dumps(rescue(a.snap, a.tier, a.out), indent=1)[:3000])


if __name__ == "__main__":
    main()
