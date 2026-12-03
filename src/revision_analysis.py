"""Analyses of the training experiments added in revision (records under $V2/revision/<exp>/runs).

  fm     Recent pathology foundation models (frozen probes) next to the 21 standard-tier methods of the main
         benchmark: worst-site and mean AUROC, rank, ICC with its exact interval, paired contrast with ERM
         (Holm-adjusted over all methods compared with ERM in the cohort, as in the main analysis).
  dglr   Domain-generalization objectives with their own learning rate: which rate was selected, and how the
         worst-site AUROC, mean AUROC, rank and contrast with ERM change.
  outer  Outer site-holdout validation of the site acceptance test. The same inner models are used twice:
         deployed at the outer site O (prior from inner folds that never saw O: 'outer') and tested at their
         own inner test site t (prior from the other inner folds, which trained on t: 'nested', as in the main
         validation). False acceptance, power and interval coverage with a site bootstrap.

    python src/revision_analysis.py fm    --out results/revision
    python src/revision_analysis.py dglr  --out results/revision
    python src/revision_analysis.py outer --out results/revision --cohorts c17 canine
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats
from scipy.special import expit, logit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stats_v2 as SV  # noqa: E402
import site_acceptance as SA  # noqa: E402
import sat_revision as SR  # noqa: E402

REPO = os.path.dirname(HERE)
V2 = os.path.join(os.environ.get("HISTOPATH_DATA", "data"), "v2")
SNAP = os.path.join(V2, "snap_final2_20261005")
COHORTS = ("c17", "canine", "midog21sn", "midogpp")
K = {"c17": 5, "canine": 5, "midog21sn": 3, "midogpp": 7}
MAIN_PROBES = SR.MAIN_PROBES
ARM_TEX = {"probe_vitb16hf_phikon": "Phikon probe", "probe_vitl16hf_phikonv2": "Phikon-v2 probe",
           "probe_vitg14hf_midnight": "Midnight probe", "probe_vith14hf_uni2h": "UNI2-h probe",
           "probe_vith14hf_virchow2": "Virchow2 probe", "probe_vitg14hf_gigapath": "Prov-GigaPath probe",
           "probe_vitg14hf_hoptimus0": "H-optimus-0 probe",
           "erm": "ERM", "probe_vit_s16_lunit_dino": "Lunit DINO probe", "probe_resnet50_lunit_bt": "Lunit BT probe",
           "he_jitter_lunit_dino": "Lunit DINO FT + H\\&E jitter", "erm_lunit_dino": "Lunit DINO FT",
           "he_jitter_lunit_bt": "Lunit BT FT + H\\&E jitter", "erm_lunit_bt": "Lunit BT FT", "he_jitter": "H\\&E jitter",
           "groupdro": "GroupDRO", "irm": "IRM", "coral": "CORAL", "mixstyle": "MixStyle", "fish": "Fish", "lisa": "LISA",
           "sam": "SAM", "macenko": "Macenko$^{\\dagger}$", "tia_style": "TIA-style$^{\\dagger}$", "simclr": "SimCLR",
           "macenko_tile": "Macenko (per tile)", "probe_resnet50_imagenet": "RN50-IN probe"}
COHORT_TEX = SR.COHORT_TEX
OUTER_ARMS_7 = ["erm", "he_jitter", "erm_lunit_bt", "he_jitter_lunit_bt", "probe_resnet50_lunit_bt",
                "probe_vit_s16_lunit_dino", "probe_vitl16hf_phikonv2"]


def records(root, tier, cohort, phase="final"):
    """{arm: {fold: {seed: rec}}}"""
    out = {}
    for f in glob.glob(os.path.join(root, "runs", tier, cohort, "fold*", "*__s*.json")):
        r = json.load(open(f))
        if r.get("phase") != phase:
            continue
        out.setdefault(r["arm"], {}).setdefault(int(r["fold"]), {})[int(r["seed"])] = r
    return out


def ymat(d, key=lambda r: r["test_at"]["id"]["auroc"]):
    """Arm matrix (list of per-fold seed arrays) in fold order."""
    return [np.array([key(d[f][s]) for s in sorted(d[f])]) for f in sorted(d)]


def main_arms(rec):
    return {a: v for a, v in rec.items() if not (a.startswith("probe_") and a not in MAIN_PROBES)}


# ============================================================================ fm
def fm(out, fm_root, tier="S"):
    import pandas as pd
    rows = []
    for c in COHORTS:
        base = main_arms(records(SNAP, tier, c))
        new = records(fm_root, tier, c)
        new = {a: v for a, v in new.items() if len(v) == K[c] and all(len(x) == 3 for x in v.values())}
        arms = {**base, **new}
        summ = {a: SV.arm_summary(ymat(v)) for a, v in arms.items()}
        worst_rank = {a: r for r, a in enumerate(sorted(summ, key=lambda a: -summ[a]["worst"]), 1)}
        con = {a: SV.paired_contrast(ymat(v), ymat(arms["erm"])) for a, v in arms.items() if a != "erm"}
        names = sorted(con)
        holm = dict(zip(names, SV.holm([con[a]["p"] for a in names])))
        for a in arms:
            icc = SV.icc1_exact_ci(ymat(arms[a]))
            ece = float(np.mean([np.mean([r["test_at"]["id"]["ece"] for r in arms[a][f].values()]) for f in arms[a]]))
            rows.append(dict(cohort=c, arm=a, new=a in new, worst=summ[a]["worst"], worst_site=summ[a]["worst_index"],
                             mean=summ[a]["mean"], rank=worst_rank[a], n_arms=len(arms), icc=icc["icc"], icc_lo=icc["lo"],
                             icc_hi=icc["hi"], ece=ece,
                             d_erm=con[a]["mean"] if a in con else np.nan, p=con[a]["p"] if a in con else np.nan,
                             p_holm=holm.get(a, np.nan), n_improved=con[a]["n_improved"] if a in con else np.nan,
                             site_means=json.dumps([round(x, 4) for x in summ[a]["domain_mean"]])))
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"fm_{tier}.csv"), index=False)
    # ICC: median over the original methods vs the new probes, per cohort
    med = {c: dict(orig=float(df[(df.cohort == c) & ~df.new].icc.median()),
                   new=float(df[(df.cohort == c) & df.new].icc.median()) if (df[(df.cohort == c)].new.any()) else None)
           for c in COHORTS}
    json.dump(dict(icc_median=med), open(os.path.join(out, f"fm_{tier}.json"), "w"), indent=1)
    return df


def fm_table(df, tab_dir, tier="S"):
    """New probes plus reference rows (ERM, the best original method, the original DINO probe) per cohort."""
    L = []
    for c in COHORTS:
        g = df[df.cohort == c]
        if not g.new.any():
            continue
        best_orig = g[~g.new].sort_values("worst", ascending=False).arm.iloc[0]
        show = [a for a in ("erm", best_orig, "probe_vit_s16_lunit_dino") if a in set(g.arm)]
        show = list(dict.fromkeys(show)) + list(g[g.new].sort_values("arm").arm)
        for i, a in enumerate(show):
            r = g[g.arm == a].iloc[0]
            pp = "--" if a == "erm" else ("$<$0.001" if r.p < 0.001 else f"{r.p:.3f}")
            ph = "--" if a == "erm" else ("$<$0.001" if r.p_holm < 0.001 else f"{r.p_holm:.3f}")
            name = ARM_TEX.get(a, a) + (" (new)" if r.new else "")
            cells = [COHORT_TEX[c] if i == 0 else "", name, f"{r.worst:.3f} ({int(r['rank'])}/{int(r.n_arms)})",
                     f"{r['mean']:.3f}", f"{r.icc:.2f} [{r.icc_lo:.2f}, {r.icc_hi:.2f}]",
                     "--" if a == "erm" else f"{r.d_erm:+.3f}", pp, ph,
                     "--" if a == "erm" else f"{int(r.n_improved)}/{K[c]}", f"{r.ece:.3f}"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[3pt]")
    os.makedirs(tab_dir, exist_ok=True)
    open(os.path.join(tab_dir, f"tab_fm_{tier}.tex"), "w").write(
        "% generated by src/revision_analysis.py fm\n"
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llrrrrrrrr@{}}\n\\toprule\n"
        r"Cohort & Method & worst (rank) & mean & ICC [95\% CI] & $\Delta$ mean vs ERM & $p$ & Holm $p$ & improved & ECE \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")


# ============================================================================ dglr
def dglr(out, root, tier="S"):
    import pandas as pd
    rows, picks = [], []
    for c in COHORTS:
        base = main_arms(records(SNAP, tier, c))
        own = records(root, tier, c)
        for f in glob.glob(os.path.join(root, "runs", tier, c, "fold*", "_dglr_selected.json")):
            t = int(os.path.basename(os.path.dirname(f))[4:])
            for arm, v in json.load(open(f)).items():
                picks.append(dict(cohort=c, fold=t, arm=arm, inherited=v["inherited_lr"], selected=v["selected_lr"]))
        pk = pd.DataFrame(picks)
        if pk.empty or not (pk.cohort == c).any():
            continue
        if (pk[pk.cohort == c].groupby("arm").fold.nunique() < K[c]).any():
            print(f"[dglr] {c}: incomplete, skipped")
            continue
        # arms with their own learning rate: own-rate records where the rate changed, else the original records
        alt = {}
        for arm in sorted(set(pk[pk.cohort == c].arm)):
            d = {}
            for t in range(K[c]):
                ch = pk[(pk.cohort == c) & (pk.arm == arm) & (pk.fold == t)].iloc[0]
                d[t] = own[arm][t] if ch.selected != ch.inherited else base[arm][t]
            alt[arm] = d
        for variant, arms in (("inherited", base), ("own", {**base, **{a: v for a, v in alt.items()}})):
            summ = {a: SV.arm_summary(ymat(v)) for a, v in arms.items()}
            rank = {a: r for r, a in enumerate(sorted(summ, key=lambda a: -summ[a]["worst"]), 1)}
            con = {a: SV.paired_contrast(ymat(v), ymat(arms["erm"])) for a, v in arms.items() if a != "erm"}
            names = sorted(con)
            holm = dict(zip(names, SV.holm([con[a]["p"] for a in names])))
            for a in alt:
                rows.append(dict(cohort=c, arm=a, variant=variant, worst=summ[a]["worst"], mean=summ[a]["mean"],
                                 rank=rank[a], n_arms=len(arms), d_erm=con[a]["mean"], p=con[a]["p"], p_holm=holm[a],
                                 n_changed=int(((pk.cohort == c) & (pk.arm == a) & (pk.selected != pk.inherited)).sum())))
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"dglr_{tier}.csv"), index=False)
    pd.DataFrame(picks).to_csv(os.path.join(out, f"dglr_picks_{tier}.csv"), index=False)
    return df


def dglr_table(df, tab_dir, tier="S"):
    L = []
    for c in COHORTS:
        g = df[df.cohort == c]
        if g.empty:
            continue
        for i, a in enumerate(sorted(set(g.arm), key=lambda x: ["groupdro", "irm", "coral", "mixstyle", "fish", "lisa"].index(x))):
            r0 = g[(g.arm == a) & (g.variant == "inherited")].iloc[0]
            r1 = g[(g.arm == a) & (g.variant == "own")].iloc[0]
            cells = [COHORT_TEX[c] if i == 0 else "", ARM_TEX[a], f"{int(r1.n_changed)}/{K[c]}",
                     f"{r0.worst:.3f} ({int(r0['rank'])})", f"{r1.worst:.3f} ({int(r1['rank'])})",
                     f"{r0['mean']:.3f}", f"{r1['mean']:.3f}", f"{r1.d_erm:+.3f}",
                     "$<$0.001" if r1.p_holm < 0.001 else f"{r1.p_holm:.3f}"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[3pt]")
    open(os.path.join(tab_dir, f"tab_dglr_{tier}.tex"), "w").write(
        "% generated by src/revision_analysis.py dglr\n"
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llrrrrrrr@{}}\n\\toprule\n"
        r" & & & \multicolumn{2}{c}{Worst site (rank of 20)} & \multicolumn{2}{c}{Mean} & \multicolumn{2}{c}{Own rate vs ERM} \\" "\n"
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" "\n"
        r"Cohort & Objective & rate changed & inherited & own & inherited & own & $\Delta$ mean & Holm $p$ \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")


# ============================================================================ outer
def _auc(y, p):
    return float(stats.mannwhitneyu(p[y], p[~y]).statistic / (y.sum() * (~y).sum()))


def outer(out, root, cohorts, tier="S", ms=SR.MS, draws=200, seed=0):
    """Per deployment (inner run evaluated at the outer site O, or at its own inner test site t): truth, prior,
    nominal decisions for the test, local labels only and development prior only, and coverage."""
    import pandas as pd
    rows = []
    for c in cohorts:
        for o in range(K[c]):
            cname = f"{c}_o{o}"
            rec = records(root, tier, cname)
            for arm, folds in rec.items():
                if arm not in OUTER_ARMS_7:      # the same seven methods for every outer site
                    continue
                inner = sorted(folds)
                if len(inner) != K[c] - 1 or any(len(folds[t]) < 2 for t in inner):
                    continue
                seeds = sorted(set.intersection(*[set(folds[t]) for t in inner]))
                truth_in = {(t, s): folds[t][s]["test_at"]["id"]["auroc"] for t in inner for s in seeds}
                preds = {}
                for t in inner:
                    for s in seeds:
                        tag = folds[t][s]["tag"]
                        d = np.load(os.path.join(root, "runs", tier, cname, f"fold{t}", tag + "_preds.npz"))
                        preds[(t, s)] = (d["y_ood_val"].astype(bool), np.nan_to_num(d["p_ood_val_id"].astype(float), nan=0.5),
                                         d["y_ood_test"].astype(bool), np.nan_to_num(d["p_ood_test_id"].astype(float), nan=0.5))
                Z_all = np.array([[logit(np.clip(truth_in[(t, s)], 1e-4, 1 - 1e-4)) for s in seeds] for t in inner])
                prior_outer = SA.fit_prior(Z_all)
                for t in inner:
                    prior_nested = SA.fit_prior(np.array([[logit(np.clip(truth_in[(u, s)], 1e-4, 1 - 1e-4)) for s in seeds]
                                                          for u in inner if u != t])) if len(inner) > 2 else None
                    for s in seeds:
                        yO, pO, yT, pT = preds[(t, s)]
                        for design, prior, y, p, site in (("outer", prior_outer, yO, pO, o), ("nested", prior_nested, yT, pT, t)):
                            if prior is None:
                                continue
                            auc = _auc(y, p)
                            rng = SA._run_rng(seed, tier, cname, arm, t, s, design)
                            p0 = SA.posterior(prior)
                            base = dict(cohort=c, outer=o, arm=arm, fold=t, seed=s, design=design, site=site, truth=auc,
                                        dev_center=float(expit(prior["center"])))
                            lo0, hi0 = (expit(SA.quantile(p0, np.array([q]))[0]) for q in (0.05, 0.95))
                            r = dict(base, m=0, cover90=float(lo0 <= auc <= hi0))
                            for T in SR.TARGETS:
                                r[f"sat_{T}"] = float(SR.q_above(p0, logit(T))[0] >= SR.Q_NOM)
                            rows.append(r)
                            for m in ms:
                                idx = np.stack([rng.choice(y.size, size=m, replace=False) for _ in range(draws)])
                                z, v, _, _ = SA.local_estimate(y[idx], p[idx])
                                ok = np.isfinite(z)
                                z, v = z[ok], v[ok]
                                post = SA.posterior(prior, z, v)
                                F = SR.post_cdf(post, np.full(z.size, logit(np.clip(auc, 1e-6, 1 - 1e-6))))
                                r = dict(base, m=m, cover90=float(np.mean((F >= 0.05) & (F <= 0.95))))
                                for T in SR.TARGETS:
                                    r[f"sat_{T}"] = float(np.mean(SR.q_above(post, logit(T)) >= SR.Q_NOM))
                                    r[f"loc_{T}"] = float(np.mean((z - logit(T)) / np.sqrt(v) >= SR.Q_NOM))
                                rows.append(r)
            print(f"[outer] {cname}: {len(rows)} rows", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, f"outer_{tier}.csv"), index=False)
    return df


def outer_report(out, tier="S", B=2000, seed=1):
    """FA / power / coverage for the outer and nested designs, with a bootstrap over sites (outer sites for the
    outer design, (outer, inner) test sites for the nested design), stratified by cohort; and the paired
    difference outer - nested within a replicate that resamples outer sites."""
    import pandas as pd
    df = pd.read_csv(os.path.join(out, f"outer_{tier}.csv"))
    res = {}
    # resampling unit: the outer site (both designs of one outer site move together)
    key = df.cohort.astype(str) + "/" + df.outer.astype(str)
    names, cl = np.unique(key.values, return_inverse=True)
    strata = np.array([n.split("/")[0] for n in names])
    W = SR.boot_counts(strata, B, seed)
    for m in sorted(df.m.unique()):
        for T in SR.TARGETS:
            r = {}
            for design in ("outer", "nested"):
                sel = ((df.design == design) & (df.m == m)).values
                bad, good = sel & (df.truth < T).values, sel & (df.truth >= T).values
                d = {}
                for rule in (("sat", "loc") if m > 0 else ("sat",)):
                    a = df[f"{rule}_{T}"].fillna(0).values
                    d[rule] = dict(far=SR.rate(W, cl, bad, a), power=SR.rate(W, cl, good, a))
                cov = SR.rate(W, cl, sel, df.cover90.values)
                r[design] = dict(n_bad=int(bad.sum()), n_good=int(good.sum()), cover90=SR.ci(cov),
                                 **{rule: dict(far=SR.ci(v["far"]), power=SR.ci(v["power"])) for rule, v in d.items()})
                r[design]["_raw"] = d
            for rule in (("sat", "loc") if m > 0 else ("sat",)):
                for what in ("far", "power"):
                    diff = r["outer"]["_raw"][rule][what] - r["nested"]["_raw"][rule][what]
                    r[f"diff_{rule}_{what}"] = dict(ci=SR.ci(diff), p=SR.p_boot(diff))
            for design in ("outer", "nested"):
                del r[design]["_raw"]
            res[f"{T}/{int(m)}"] = r
    # how far the prior centre sits from the truth (calibration of the development prior)
    g = df[df.m == 0]
    res["prior_bias"] = {d: dict(mean_center_minus_truth=float((g[g.design == d].dev_center - g[g.design == d].truth).mean()),
                                 mae=float((g[g.design == d].dev_center - g[g.design == d].truth).abs().mean()),
                                 n=int((g.design == d).sum()))
                         for d in ("outer", "nested")}
    json.dump(res, open(os.path.join(out, f"outer_report_{tier}.json"), "w"), indent=1)
    return res


def outer_table(out, tab_dir, tier="S"):
    r = json.load(open(os.path.join(out, f"outer_report_{tier}.json")))
    L = []
    for T in SR.TARGETS:
        for i, m in enumerate((0, 50, 100, 200)):
            d = r[f"{T}/{m}"]
            cells = [f"{T:.2f}" if i == 0 else "", str(m)]
            for design in ("nested", "outer"):
                x = d[design]["sat"]
                cells += [SR._pc(x["far"]), SR._pc0(x["power"])]
            dd = d["diff_sat_far"]["ci"]
            dp = d["diff_sat_power"]["ci"]
            cells += [f"{100 * dd[0]:+.1f} ({100 * dd[1]:+.1f}, {100 * dd[2]:+.1f})",
                      f"{100 * dp[0]:+.1f} ({100 * dp[1]:+.1f}, {100 * dp[2]:+.1f})",
                      SR._pc0(d["outer"]["cover90"]) if m > 0 else "--"]
            L.append(" & ".join(cells) + r" \\")
        L.append(r"\addlinespace[2pt]")
    open(os.path.join(tab_dir, f"tab_outer_{tier}.tex"), "w").write(
        "% generated by src/revision_analysis.py outer\n"
        "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}\n\\toprule\n"
        r" & & \multicolumn{2}{c}{Nested (main design)} & \multicolumn{2}{c}{Outer site-holdout} & \multicolumn{2}{c}{Outer $-$ nested (pp)} & \\" "\n"
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}" "\n"
        r"$T$ & $m$ & FA (\%) & power (\%) & FA (\%) & power (\%) & FA & power & cover. (\%) \\" "\n"
        "\\midrule\n" + "\n".join(L[:-1]) + "\n\\bottomrule\n\\end{tabular*}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fm", "dglr", "outer", "outer_report", "tables"])
    ap.add_argument("--out", default=os.path.join(REPO, "results", "revision"))
    ap.add_argument("--tabs", default=os.path.join(REPO, "outputs", "tables"))
    ap.add_argument("--cohorts", nargs="+", default=["c17", "canine"])
    a = ap.parse_args()
    if a.cmd == "fm":
        fm_table(fm(a.out, os.path.join(V2, "revision", "fm")), a.tabs)
    elif a.cmd == "dglr":
        dglr_table(dglr(a.out, os.path.join(V2, "revision", "dglr")), a.tabs)
    elif a.cmd == "outer":
        outer(a.out, os.path.join(V2, "revision", "outer"), a.cohorts)
        outer_report(a.out)
        outer_table(a.out, a.tabs)
    elif a.cmd == "outer_report":
        outer_report(a.out)
        outer_table(a.out, a.tabs)


if __name__ == "__main__":
    main()
