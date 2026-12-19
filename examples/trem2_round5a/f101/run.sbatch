#!/bin/bash
# F101 smoke/production wrapper. The campaign scripts are invoked by the caller.
# This wrapper deliberately keeps model paths in the environment instead of the repo.
#SBATCH --partition=nitrogen
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/trem2_%j.out
#SBATCH --error=logs/trem2_%j.err
set -euo pipefail
source /home/amax/.slurm/gpu_guard.sh 2>/dev/null || true
: "${SLURM_JOB_GPUS:?Slurm did not allocate a GPU}"
: "${HF4_ENV:?Set HF4_ENV before submission}"
: "${HF4_MODEL_DIR:?Set HF4_MODEL_DIR before submission}"
: "${HF4_DB_DIR:?Set HF4_DB_DIR before submission}"
exec "$@"
