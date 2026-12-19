#!/bin/bash
#SBATCH --job-name=tr2_r5a
#SBATCH --partition=all
#SBATCH --nodelist=localhost
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail
source /home/amax/.slurm/gpu_guard.sh
: "${SLURM_JOB_GPUS:?no GPU}"
root=$1
stage=$2
name=$3
[[ "$stage" == production ]]
cd "$root"
if [[ "$stage" == production ]]; then sha256sum -c --quiet production/SHA256SUMS; fi
w="$root/$stage/runs/$SLURM_JOB_ID/$name"
mkdir -p "$(dirname "$w")"
mkdir "$w"
export TREM2_ROOT="$root" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1 DATA_PATH=/data/codex/tools/RFD4-Proteina/data_path
g=/home/amax/.slurm/bin/gpu-run
pd=/data/codex/tools/pdflow/.venv/bin
hf4=/home/amax/.conda/envs/highfold4
stamp(){ echo "$1 $(date +%s.%N)" | tee -a "$w/timing.txt"; }
group=$("$g" "$pd/python" -I -c "import sys;sys.path.insert(0,'$root');from prepare import item_of;print(item_of('$stage','$name')['group'])")
scontrol show job -o "$SLURM_JOB_ID" > "$w/slurm.txt"
stamp start
"$g" "$pd/python" "$root/prepare.py" setup "$stage" "$name" "$w/rf"
cd "$w/rf"
"$g" "$pd/pdflow" --config "$w/rf/backends.yaml" design --campaign "$w/rf"
"$g" "$pd/python" "$root/../rfdf4_sweep/collect.py" "$w/rf" "$group"
"$g" "$pd/python" "$root/../rfdf4_sweep/reference_qc.py" "$w/rf"
touch DONE
stamp generated
cd "$w"
"$g" "$pd/python" "$root/prepare.py" inputs "$stage" "$name" "$w"
stamp prepared
"$g" bash "$root/scripts/binder_campaign/campaign10/run_predictor_batch.sh" --predictor opendde2 --input-dir "$w/_inputs/opendde2" --out "$w/opendde2/screen_opendde2.json" >"$w/opendde2.log" 2>&1
stamp opendde2
PYTHONPATH="$hf4/share/highfold4/src" "$g" "$hf4/bin/python" -I "$root/hf4_check.py" "$w/_inputs/highfold4" "$w/index.json"
"$g" bash "$root/run_hf4.sh" "$w/_inputs/highfold4" "$w/highfold4/_raw" "$w/jax_cache" >"$w/highfold4.log" 2>&1
stamp highfold4
"$g" "$pd/python" "$root/finalize.py" "$w"
if [[ "$stage" == production ]]; then
 "$g" "$pd/python" "$root/rollup.py" "$stage"
fi
stamp finished
touch "$w/COMPLETE"
