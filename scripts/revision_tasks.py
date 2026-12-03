"""Task lists (one shell command per line) for the revision experiments, for scripts/slurm/gpu_queue.py.

    python scripts/revision_tasks.py fm    --cohorts c17,canine,midog21sn,midogpp > tasks_fm.txt
    python scripts/revision_tasks.py fm    --arms probe_vith14hf_uni2h,probe_vith14hf_virchow2,probe_vitg14hf_gigapath \
                                           --plan_suffix _gated > tasks_fm_gated.txt   # needs gated HF access
    python scripts/revision_tasks.py outer --cohorts c17,canine                 > tasks_outer.txt
    python scripts/revision_tasks.py dglr  --cohorts c17,canine,midog21sn,midogpp > tasks_dglr.txt

fm     frozen linear probes of recent pathology foundation models on the main folds (standard tier, seeds 0-2);
       one plan per fold, run by src/run_v2.py into $V2/revision/fm.
outer  outer site-holdout folds (src/run_revision.py --exp outer) for every outer site O and inner fold t != O.
dglr   method-specific learning rates of the domain-generalization objectives on the main folds.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
N_FOLDS = {"c17": 5, "canine": 5, "midog21sn": 3, "midogpp": 7}   # as src/common.py (no torch import here)

FM_ARMS = ["probe_vitb16hf_phikon", "probe_vitl16hf_phikonv2", "probe_vitg14hf_midnight"]
GATED_ARMS = ["probe_vith14hf_uni2h", "probe_vith14hf_virchow2", "probe_vitg14hf_gigapath", "probe_vitg14hf_hoptimus0"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["fm", "outer", "dglr"])
    ap.add_argument("--cohorts", default="c17,canine,midog21sn,midogpp")
    ap.add_argument("--arms", default=None, help="fm: comma list (default: the open models)")
    ap.add_argument("--plan_dir", default=os.path.join(REPO, "scripts", "slurm", "plans", "revision_fm"))
    ap.add_argument("--plan_suffix", default="", help="fm: plan-file suffix, e.g. _gated, so plans of another arm "
                                                         "set do not overwrite these")
    a = ap.parse_args()
    v2 = "$HISTOPATH_DATA/v2"
    for cohort in a.cohorts.split(","):
        K = N_FOLDS[cohort]
        if a.exp == "fm":
            os.makedirs(a.plan_dir, exist_ok=True)
            arms = a.arms.split(",") if a.arms else FM_ARMS
            for t in range(K):
                jobs = [dict(arm=arm, seed=s, hp={}, tta=[], pcam=False, phase="final") for arm in arms
                        for s in (0, 1, 2)]
                p = os.path.join(a.plan_dir, f"S_{cohort}_fold{t}{a.plan_suffix}.json")
                json.dump(dict(tier="S", cohort=cohort, fold=t, phase="final", jobs=jobs), open(p, "w"), indent=1)
                print(f"python src/run_v2.py --plan {os.path.relpath(p, REPO)} --out_root {v2}/revision/fm/runs "
                      f"--feats_root {v2}/revision/fm/feats")
        elif a.exp == "outer":
            for o in range(K):
                for t in range(K):
                    if t != o:
                        print(f"python src/run_revision.py --exp outer --tier S --cohort {cohort}_o{o} --fold {t}")
        else:
            for t in range(K):
                print(f"python src/run_revision.py --exp dglr --tier S --cohort {cohort} --fold {t}")


if __name__ == "__main__":
    main()
