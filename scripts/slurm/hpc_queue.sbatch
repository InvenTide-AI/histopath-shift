#!/bin/bash
# Revision experiments on the reserved A100 partition (BITS Pilani Sharanga HPC; adapt partition, account, QOS and
# paths for another cluster):  sbatch scripts/slurm/hpc_queue.sbatch TASKS.txt [per_gpu]
#SBATCH --job-name=hshift_q
#SBATCH --partition=a100_resv
#SBATCH --account=bits
#SBATCH --qos=long_a100
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/queue_%j.out
set -euo pipefail
TASKS=${1:?usage: hpc_queue.sbatch TASKS.txt [per_gpu]}
PER_GPU=${2:-3}
export HISTOPATH_DATA=${HISTOPATH_DATA:-/scratch/ambpdc/hshift_data}
export HF_HOME=${HF_HOME:-/scratch/ambpdc/hf_cache}
export HF_TOKEN_PATH=${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH=/scratch/ambpdc/conda/envs/hshift/bin:$PATH
cd "${SLURM_SUBMIT_DIR:-.}"
nvidia-smi -L
python scripts/slurm/gpu_queue.py "$TASKS" --per_gpu "$PER_GPU"
