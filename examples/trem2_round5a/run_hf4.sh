#!/bin/bash
# HighFold4 (local head-tail adapter over AF3 weights) batch inference for one Round 5a job.
# usage: run_hf4.sh <input_dir> <output_dir> <jax_cache_dir>
set -euo pipefail
source /home/amax/.slurm/gpu_guard.sh
: "${SLURM_JOB_GPUS:?}"
inputs=$1
out=$2
cache=$3
envdir=${HF4_ENV:?Set HF4_ENV to the dedicated HighFold4 environment}
src=$envdir/share/highfold4
export CUDA_HOME="$envdir/lib/python3.12/site-packages/nvidia/cuda_nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$src/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_HOME"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS=1
test -d "$inputs" && test ! -e "$out"
mkdir -p "$(dirname "$out")" "$cache"
/home/amax/.slurm/bin/gpu-run "$envdir/bin/highfold4" --use_bonds=true --use_offsets=false \
 --input_dir="$inputs" --output_dir="$out" --model_dir="${HF4_MODEL_DIR:?Set HF4_MODEL_DIR to the AF3 model directory}" --db_dir="${HF4_DB_DIR:?Set HF4_DB_DIR to the AF3 database directory}" \
 --run_data_pipeline=false --run_inference=true --num_recycles=10 --num_diffusion_samples=3 \
 --buckets=512 --flash_attention_implementation=cudnn --jax_compilation_cache_dir="$cache"
