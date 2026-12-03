"""Training experiments added in revision, run as one process per fold (the fold cache is loaded once).

  outer  Outer site-holdout. For an outer site O of a cohort, fold t of the cohort `<cohort>_o<O>` trains on every
         site except t and O, tests on t and evaluates on O (the 'ood_val' split of that cache, built by the
         data/prepare_*.py --outer option). Hyperparameters are re-tuned inside the fold exactly as in the main
         protocol (seed 0, in-distribution validation of the training sites only): ResNet-50 SGD learning rate on
         ERM, ViT AdamW learning rate on DINO ERM, Barlow Twins learning rate on Barlow Twins ERM, then the H&E
         jitter strength at the selected ResNet-50 rate. Site O therefore influences neither training, model
         selection nor hyperparameters of any model of the outer-O design.
  dglr   Method-specific learning rates for the domain-generalization objectives (main folds). Each objective keeps
         its own selected method hyperparameters and gets its own learning rate, tuned on its own in-distribution
         validation from the same grid as ERM; final seeds are rerun where the selected rate differs from the
         inherited ERM rate.

    python src/run_revision.py --exp outer --tier S --cohort c17_o0 --fold 1
    python src/run_revision.py --exp dglr  --tier S --cohort canine --fold 3
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import run_v2 as R  # noqa: E402
from make_plan import LR_GRID_S, LR_GRID_VIT, LR_GRID_BT, GRID, SEEDS, load_selected  # noqa: E402

OUTER_ARMS = ["erm", "he_jitter", "erm_lunit_bt", "he_jitter_lunit_bt", "erm_lunit_dino", "he_jitter_lunit_dino",
              "probe_resnet50_lunit_bt", "probe_vit_s16_lunit_dino", "probe_vitl16hf_phikonv2"]
# the outer site-holdout uses seven methods: the two DINO ViT fine-tunes (the slowest runs) are left out to save
# compute; the first canine folds also ran them, and the analysis uses the methods common to all folds
OUTER_ARMS_7 = [a for a in OUTER_ARMS if a not in ("erm_lunit_dino", "he_jitter_lunit_dino")]
DG_ARMS = ["groupdro", "irm", "coral", "mixstyle", "fish", "lisa"]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def id_val_at_id(rec):
    sid = rec["selected"]["id"]
    ck = next(c for c in rec["checkpoints"] if c["step"] == sid)
    return (ck["id_val"] or {}).get("auroc")


def run_and_read(ctx, job):
    """Run (or reuse) one job; return its record."""
    _, _, _, tag = R.job_tag(job, ctx.tier)
    R.run_job(ctx, job)
    return json.load(open(os.path.join(ctx.out_dir, tag + ".json")))


def pick(recs, key):
    """Best config by in-distribution validation AUROC at the ID-selected checkpoint; diverged runs only if all
    diverged; ties -> smallest hp string (as select_hparams.pick)."""
    rows = [(r.get("status", "ok") == "diverged", -(id_val_at_id(r) if id_val_at_id(r) is not None else -1.0),
             json.dumps({k: r["hparams"][k] for k in key}, sort_keys=True), r) for r in recs]
    ok = [x for x in rows if not x[0]] or rows
    best = sorted(ok, key=lambda x: (x[1], x[2]))[0][3]
    return {k: best["hparams"][k] for k in key}, [dict(hp={k: r["hparams"][k] for k in key},
                                                      id_val=id_val_at_id(r), status=r.get("status", "ok"))
                                                 for r in recs]


def set_phase(ctx, phase, root):
    ctx.phase = phase
    ctx.out_dir = os.path.join(root, ctx.tier, ctx.cohort, f"fold{ctx.fold_id}")
    os.makedirs(ctx.out_dir, exist_ok=True)


def outer(ctx, a):
    tune_root, final_root = os.path.join(a.root, "runs_tune"), os.path.join(a.root, "runs")
    set_phase(ctx, "tune", tune_root)
    sel = {}
    need = {"_base": True,
            "_vit": any(x in a.arms for x in ("erm_lunit_dino", "he_jitter_lunit_dino")),
            "_bt": any(x in a.arms for x in ("erm_lunit_bt", "he_jitter_lunit_bt"))}
    for arm, grid, key in (("erm", LR_GRID_S, "_base"), ("erm_lunit_dino", LR_GRID_VIT, "_vit"),
                           ("erm_lunit_bt", LR_GRID_BT, "_bt")):
        if not need[key]:          # no arm of this backbone in this run: its learning rate is not needed
            continue
        recs = [run_and_read(ctx, dict(arm=arm, seed=0, hp={"lr": lr}, phase="tune", pcam=False)) for lr in grid]
        sel[key], sel[key + "_all"] = pick(recs, ["lr"])
    recs = [run_and_read(ctx, dict(arm="he_jitter", seed=0, hp={"lr": sel["_base"]["lr"], **g}, phase="tune",
                                   pcam=False)) for g in GRID["he_jitter"]]
    sel["he_jitter"], sel["he_jitter_all"] = pick(recs, ["jitter"])
    C.atomic_json(sel, os.path.join(ctx.out_dir, "_selected.json"))
    log(f"selected: { {k: v for k, v in sel.items() if not k.endswith('_all')} }")
    set_phase(ctx, "final", final_root)
    jit = sel["he_jitter"]
    hp_of = {"erm": sel["_base"], "he_jitter": {**sel["_base"], **jit}}
    if "_bt" in sel:
        hp_of.update(erm_lunit_bt=sel["_bt"], he_jitter_lunit_bt={**sel["_bt"], **jit})
    if "_vit" in sel:
        hp_of.update(erm_lunit_dino=sel["_vit"], he_jitter_lunit_dino={**sel["_vit"], **jit})
    for arm in a.arms:
        for s in SEEDS[ctx.tier]:
            job = dict(arm=arm, seed=s, hp=hp_of.get(arm, {}), phase="final", pcam=False,
                       tta=["bnadapt"] if arm == "erm" else [])
            if arm in hp_of:
                job["hpkey"], job["hp_source"] = "selected", "run_revision:outer:per_fold_id_val"
            R.run_job(ctx, job)


def dglr(ctx, a):
    sel_main = load_selected(a.selected)
    fold = str(int(ctx.fold_id))
    tune_root, final_root = os.path.join(a.root, "runs_tune"), os.path.join(a.root, "runs")
    summary = {}
    for arm in a.arms:
        entry = sel_main[ctx.tier][ctx.cohort][arm]["folds"][fold]
        mhp = {k: v for k, v in entry["hp"].items() if k != "lr"}
        inherited = sel_main[ctx.tier][ctx.cohort]["_base"]["folds"][fold]["lr"]
        set_phase(ctx, "tune", tune_root)
        recs = [run_and_read(ctx, dict(arm=arm, seed=0, hp={"lr": lr, **mhp}, phase="tune", pcam=False))
                for lr in LR_GRID_S]
        best, allv = pick(recs, ["lr"])
        summary[arm] = dict(method_hp=mhp, inherited_lr=inherited, selected_lr=best["lr"], all=allv)
        log(f"{arm}: inherited lr {inherited}, own lr {best['lr']}")
        set_phase(ctx, "final", final_root)
        if best["lr"] != inherited or a.always_final:
            for s in SEEDS[ctx.tier]:
                R.run_job(ctx, dict(arm=arm, seed=s, hp={"lr": best["lr"], **mhp}, phase="final", pcam=False,
                                    hpkey="ownlr", hp_source="run_revision:dglr:per_fold_id_val"))
    C.atomic_json(summary, os.path.join(final_root, ctx.tier, ctx.cohort, f"fold{ctx.fold_id}",
                                        "_dglr_selected.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["outer", "dglr"])
    ap.add_argument("--tier", default="S")
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--arms", default=None)
    ap.add_argument("--root", default=None, help="records root (default $V2/revision/<exp>)")
    ap.add_argument("--selected", default=os.path.join(os.path.dirname(C.HERE), "results", "selected_hparams.json"))
    ap.add_argument("--always_final", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.arms:
        a.arms = a.arms.split(",")
    elif a.exp == "outer":
        a.arms = OUTER_ARMS_7
    else:
        a.arms = DG_ARMS
    a.root = a.root or os.path.join(C.V2, "revision", a.exp)
    # a run_v2 argument namespace for the shared context
    ra = argparse.Namespace(cache_root=C.V2, cache_dir=None, out_root=None, ssl_root=os.path.join(C.V2, "ssl"),
                            feats_root=os.path.join(a.root, "feats"), device=a.device, force=False,
                            no_auto_ssl=True, hp_all=[])
    ctx = R.Ctx(ra, a.tier, a.cohort, a.fold, "tune")
    t0 = time.time()
    (outer if a.exp == "outer" else dglr)(ctx, a)
    log(f"done in {time.time() - t0:.0f}s")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
