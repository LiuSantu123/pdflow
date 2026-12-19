#!/bin/bash
# Project-local v2 and Mol-1 extension to the campaign10 folder runner.
set -euo pipefail
source /home/amax/.slurm/gpu_guard.sh
: "${SLURM_JOB_GPUS:?}" "${TREM2_ROOT:?}"
while (($#)); do
 case "$1" in
 --predictor) pred=$2;;
 --input-dir) inputs=$2;;
 --out) out=$2;;
 *) exit 2;;
 esac
 shift 2
done
[[ -d "$inputs" && ! -e "$out" ]]
work=$(dirname "$out")
mkdir "$work"
g=/home/amax/.slurm/bin/gpu-run
args=(-i "$inputs" -o "$work/_raw" -s 42 -e 2 -c 10 -p 25 --device cuda --dtype bf16 --use_msa true --need_atom_confidence true --triatt_kernel cuequivariance --trimul_kernel cuequivariance)
case "$pred" in
opendde2)
 "$g" env -u LD_LIBRARY_PATH OPENDDE_ROOT_DIR=/home/amax/.cache/opendde /data/codex/tools/OpenDDE/.venv/bin/opendde pred "${args[@]}" -n opendde_v2 --use_template false ;;
mol1)
 "$g" env -u LD_LIBRARY_PATH "PATH=/home/amax/.conda/envs/mol-1/bin:$PATH" "MOL_ROOT_DIR=$TREM2_ROOT/assets/mol_runtime" LAYERNORM_TYPE=torch /home/amax/.conda/envs/mol-1/bin/mol pred "${args[@]}" -n mol-1-base --use_template true ;;
*) exit 2;;
esac
"$g" /data/codex/tools/pdflow/.venv/bin/python "$TREM2_ROOT/screen.py" "$work/_raw" "$out" "$pred"
