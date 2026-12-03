#!/bin/bash
# Unpack the run records shipped in records/ into $HISTOPATH_DATA/v2 (default: ./data/v2).
#   snap_final2_20261005/{runs,runs_tune}    the frozen snapshot behind every table and figure (id 1381bdd759f9)
#   runs_quarantine_bt_lr, runs_quarantine_macenko_prefix, runs_diag   records used only in the appendices
#   revision/{outer,dglr,fm}                  the experiments added in revision (docs/REVISION.md)
set -euo pipefail
cd "$(dirname "$0")/.."
( cd records && sha256sum -c SHA256SUMS --ignore-missing )
V2="${HISTOPATH_DATA:-data}/v2"
SNAP="$V2/snap_final2_20261005"
mkdir -p "$SNAP"
tar -xJf records/v2_final_runs.tar.xz -C "$SNAP"
tar -xJf records/v2_tuning_runs.tar.xz -C "$SNAP"
cp records/SNAPSHOT.json "$SNAP/"
# minimal test predictions (labels + ID-selected probabilities) used by the site acceptance test
for t in C S; do tar -xf "records/v2_test_predictions_$t.tar" -C "$SNAP"; done
for a in v2_quarantine_bt_lr v2_quarantine_macenko_prefix v2_diagnostics_macenko; do
  tar -xJf "records/$a.tar.xz" -C "$V2"
done
# revision experiments (docs/REVISION.md): JSON records and minimal predictions under $V2/revision
if [ -f records/v2_revision_runs.tar.xz ]; then
  mkdir -p "$V2/revision"
  tar -xJf records/v2_revision_runs.tar.xz -C "$V2/revision"
  for a in fm outer_c17a outer_c17b outer_canine; do tar -xf "records/v2_revision_predictions_$a.tar" -C "$V2/revision"; done
fi
# v1 records behind Supplementary Note S15: the five-hospital grid (runs/, checked by
# src/stats_tests/test_v1_regression.py) and the single-hospital and NCT-CRC-HE case studies (v1/)
for a in v1_fivehospital_case_study v1_case_studies_extra; do
  tar -xJf "records/$a.tar.xz" -C "${HISTOPATH_DATA:-data}"
done
echo "records unpacked under $V2 ($(find "$SNAP/runs" -name '*.json' | wc -l) final, $(find "$SNAP/runs_tune" -name '*.json' | wc -l) tuning)"
