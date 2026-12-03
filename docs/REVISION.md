# Revision analyses (Scientific Reports, 2026)

Analyses and experiments added in response to the reviewers. Every one of them leaves the published site
acceptance test (SAT, `src/site_acceptance.py`) and the published runs unchanged; they exercise the test in new
ways, add new runs next to the old ones, and write their outputs to `results/sat_revision/` and
`results/revision/`. Commands assume the repository root, `export HISTOPATH_DATA=/path/to/data` and the
environment of `requirements.txt` (plus `transformers` for the recent foundation models).

## 1. CPU only, from the shipped records (`make sat-revision`)

`src/sat_revision.py` replays the published validation draws exactly (same RNG keys, same order; the nominal
decisions agree with `results/site_acceptance/sat_rows_*.csv` to within one draw in 200) and stores, for every
run, sample size, target and rule, the whole acceptance curve over the decision threshold.

| Command | What it adds | Output |
|---|---|---|
| `sat_revision.py draws --tier S\|C` | replayed draws, acceptance curves, sensitivity / specificity at threshold 0.5, three-way decisions | `curves_{S,C}.npz`, `runs_{S,C}.csv` |
| `sat_revision.py report --tier S\|C` | 95 % intervals from a bootstrap over held-out sites (stratified by cohort); paired SAT − local-labels tests; power at matched false acceptance; label ratio, pooled, per cohort and without MIDOG 2021 | `report_{S,C}.json` |
| `sat_revision.py prevalence --tier S` | label planner and decisions at local prevalences 0.1–0.5 | `prevalence_S.{json,csv}` |
| `sat_revision.py rescue --tier S` | what helped at sites that failed (BN-adapt, other methods) | `rescue_S.json` |
| `sat_revision.py tables --tier S` | LaTeX tables | `outputs/tables/tab_sat_*_S.tex` |

`src/make_figures_v2.py --only F10` redraws Fig. 2 with the site-bootstrap intervals.

## 2. Slide-level sampling (needs the fold caches)

The fold caches are rebuilt from the public data with the scripts of `docs/REPRODUCE.md` (standard tier only:
`--patch 96`). They give the slide (Camelyon17: WILDS slide, i.e. patient × node; canine: slide) or image (MIDOG)
of every test patch. The test labels of every saved prediction file must equal the rebuilt cache row for row,
which `sat_revision.py clustered` asserts.

    python src/sat_revision.py clustered        --tier S --out results/sat_revision
    python src/sat_revision.py clustered_report --tier S --out results/sat_revision

Local labels come from 3, 5 or 10 random slides; the local AUROC variance is Hanley–McNeil or the clustered
estimator of Obuchowski (1997) (the larger of the two); decisions are judged against the full-site AUROC and
against a disjoint reference (the slides, or patches, not sampled).

## 3. GPU experiments

All three run as one process per fold (`src/run_revision.py`, `src/run_v2.py`) and were run on two NVIDIA A100
80 GB GPUs with `scripts/slurm/gpu_queue.py` (several folds per GPU; `scripts/slurm/hpc_queue.sbatch` is the
SLURM wrapper for the cluster used). `scripts/revision_tasks.py` writes the task lists.

| Experiment | Caches | Command | Records |
|---|---|---|---|
| Recent foundation models (Phikon, Phikon-v2, Midnight; gated: UNI2-h, Virchow2, Prov-GigaPath) as frozen probes, main folds | main | `revision_tasks.py fm` (gated: see below) | `$V2/revision/fm/runs` |
| Outer site-holdout (Camelyon17, canine): every site removed from training, tuning, selection and prior | `prepare_{c17,canine}.py --outer "0 1 2 3 4"` | `revision_tasks.py outer` | `$V2/revision/outer/{runs,runs_tune}` |
| Own learning rate for the six domain-generalization objectives, main folds | main | `revision_tasks.py dglr` | `$V2/revision/dglr/{runs,runs_tune}` |

Analyses and tables:

    python src/revision_analysis.py fm     # results/revision/fm_S.*, outputs/tables/tab_fm_S.tex
    python src/revision_analysis.py dglr   # results/revision/dglr_S.*, outputs/tables/tab_dglr_S.tex
    python src/revision_analysis.py outer  # results/revision/outer_*, outputs/tables/tab_outer_S.tex
    python src/sat_revision.py draws  --tier S --snap $V2/revision/fm --out results/sat_revision/fm --all_probes
    python src/sat_revision.py report --tier S --out results/sat_revision/fm   # the test on the six probes

`scripts/slurm/revision_final.sh` runs all of these. The records of these runs (no weights) are shipped as
`records/v2_revision_runs.tar.xz` (JSON records), `records/v2_revision_predictions_fm.tar` and
`records/v2_revision_predictions_outer_{c17a,c17b,canine}.tar` (labels and ID-selected probabilities, test and outer site), packed by
`scripts/pack_revision_records.py` and unpacked by `scripts/unpack_records.sh` into `$V2/revision`. With them, every
analysis above runs without a GPU.

The revision added 2,511 runs (outer site-holdout 1,365, own learning rates 786, foundation-model probes 360) and
used about 38 A100 GPU-hours. Two jobs per 80 GB GPU ran out of memory for the ViT-g models (Midnight,
Prov-GigaPath) during feature extraction; run these one per GPU (`hpc_queue.sbatch TASKS 1`). Finished runs are
reused, so failed tasks can simply be queued again.

## Gated foundation models

UNI2-h (`MahmoodLab/UNI2-h`, CC BY-NC-ND 4.0), Virchow2 (`paige-ai/Virchow2`, CC BY-NC-ND 4.0) and Prov-GigaPath
(`prov-gigapath/prov-gigapath`, Apache 2.0) are released after the user accepts each model's terms of access on the
HuggingFace Hub. With a read token of an account that has access (a fine-grained token with read access to public
gated repositories, in the file named by `HF_TOKEN_PATH`):

    python scripts/revision_tasks.py fm --arms probe_vith14hf_uni2h,probe_vith14hf_virchow2,probe_vitg14hf_gigapath \
        --plan_suffix _gated > tasks_fm_gated.txt
    HF_TOKEN_PATH=~/.cache/huggingface/token sbatch scripts/slurm/hpc_queue.sbatch tasks_fm_gated.txt 1

`--plan_suffix` keeps these plans apart from those of the open models. `src/backbones.py` also defines
H-optimus-0 (`probe_vitg14hf_hoptimus0`), which was not run.
