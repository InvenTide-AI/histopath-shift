#!/bin/bash
# Fold caches for the revision analyses (CPU only), BITS Pilani Sharanga HPC:
#   sbatch scripts/slurm/hpc_prep.sbatch "<python command>" ["<python command>" ...]
#SBATCH --job-name=hshift_prep
#SBATCH --partition=a100_resv
#SBATCH --account=bits
#SBATCH --qos=long_a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=logs/prep_%j.out
set -euo pipefail
export HISTOPATH_DATA=${HISTOPATH_DATA:-/scratch/ambpdc/hshift_data}
export PYTHONUNBUFFERED=1
export PATH=/scratch/ambpdc/conda/envs/hshift/bin:$PATH
cd "${SLURM_SUBMIT_DIR:-.}"
for cmd in "$@"; do echo "### $cmd"; eval "$cmd"; done
echo PREP_DONE
