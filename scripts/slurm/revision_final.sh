#!/bin/bash
# Analyses of the revision GPU experiments (CPU): run after the queue of scripts/revision_tasks.py has finished.
set -euo pipefail
V2=$HISTOPATH_DATA/v2
python src/revision_analysis.py fm
python src/revision_analysis.py dglr
python src/revision_analysis.py outer --cohorts c17 canine
python src/sat_revision.py draws  --tier S --snap $V2/revision/fm --out results/sat_revision/fm --all_probes
python src/sat_revision.py report --tier S --out results/sat_revision/fm --B 2000
