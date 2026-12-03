"""Pack the records of the revision experiments into records/ (run once, where the runs were made).

    python scripts/pack_revision_records.py --src $HISTOPATH_DATA/v2/revision --out records

Writes
  v2_revision_runs.tar.xz               every JSON record (final and tuning runs, and the per-fold selection files) of
                                        revision/{outer,dglr,fm}, paths relative to $HISTOPATH_DATA/v2/revision
  v2_revision_predictions_fm.tar        test labels (int8) and ID-selected test probabilities (float32) of the
                                        foundation-model probes (src/sat_revision.py draws --snap .../revision/fm)
  v2_revision_predictions_outer_{c17a,c17b,canine}.tar
                                        the same plus the outer-site (ood_val) labels and probabilities of the outer
                                        site-holdout final runs (Camelyon17 outer sites 0-2 and 3-4, canine; src/revision_analysis.py outer)
As for the main records, the cluster data root in path fields is replaced by $HISTOPATH_DATA, and model weights
(*.pt) are not included.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import tarfile

import numpy as np

_OUTER = ("y_ood_test", "p_ood_test_id", "y_ood_val", "p_ood_val_id")
# archive name -> (experiment, cohort glob, arrays kept); the split keeps each file below GitHub's 50 MB warning
KEEP = {"fm": ("fm", "*", ("y_ood_test", "p_ood_test_id")),
        "outer_c17a": ("outer", "c17_o[012]", _OUTER),
        "outer_c17b": ("outer", "c17_o[34]", _OUTER),
        "outer_canine": ("outer", "canine_o*", _OUTER)}


def _add_bytes(tar, name, data):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
    tar.addfile(ti, io.BytesIO(data))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="$HISTOPATH_DATA/v2/revision")
    ap.add_argument("--out", default="records")
    a = ap.parse_args()
    src = os.path.abspath(a.src)
    data_root = os.path.dirname(os.path.dirname(src))          # $HISTOPATH_DATA
    os.makedirs(a.out, exist_ok=True)
    n = 0
    with tarfile.open(os.path.join(a.out, "v2_revision_runs.tar.xz"), "w:xz") as tar:
        for f in sorted(glob.glob(os.path.join(src, "*", "runs*", "*", "*", "fold*", "*.json"))):
            txt = open(f).read().replace(data_root, "$HISTOPATH_DATA")
            json.loads(txt)                                     # still valid JSON
            _add_bytes(tar, os.path.relpath(f, src), txt.encode())
            n += 1
    print(f"v2_revision_runs.tar.xz: {n} JSON files")
    for name, (exp, cohorts, keys) in KEEP.items():
        n = 0
        with tarfile.open(os.path.join(a.out, f"v2_revision_predictions_{name}.tar"), "w") as tar:
            for f in sorted(glob.glob(os.path.join(src, exp, "runs", "*", cohorts, "fold*", "*_preds.npz"))):
                d = np.load(f)
                buf = io.BytesIO()
                np.savez(buf, **{k: (d[k].astype(np.int8) if k.startswith("y_") else d[k].astype(np.float32))
                                 for k in keys})
                _add_bytes(tar, os.path.relpath(f, src), buf.getvalue())
                n += 1
        print(f"v2_revision_predictions_{name}.tar: {n} prediction files")


if __name__ == "__main__":
    main()
