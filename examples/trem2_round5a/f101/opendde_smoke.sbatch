#!/bin/bash
# F101 OpenDDE2 smoke. Slurm supplies CUDA_VISIBLE_DEVICES on this cluster.
#SBATCH --partition=nitrogen
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=smoke_logs/opendde_%j.out
#SBATCH --error=smoke_logs/opendde_%j.err
set -euo pipefail
: "${SLURM_JOB_GPUS:?no GPU allocated}"
: "${CUDA_VISIBLE_DEVICES:?Slurm did not export CUDA_VISIBLE_DEVICES}"
ROOT=${TREM2_F101_ROOT:?set TREM2_F101_ROOT}
OD=${OPENDDE_BIN:?set OPENDDE_BIN}
export OPENDDE_ROOT_DIR=${OPENDDE_ROOT_DIR:?set OPENDDE_ROOT_DIR}
mkdir -p "$ROOT/opendde_smoke/input" "$ROOT/opendde_smoke/output"
rm -f "$ROOT/opendde_smoke/input"/*.json "$ROOT/opendde_smoke/input"/pep.a3m
python - <<'PY'
import json, os
from pathlib import Path
root=Path(os.environ['TREM2_F101_ROOT'])
src=json.loads((root/'smoke_one/C2_L14_rep0_b79.json').read_text())
rec,pep=[x['protein'] for x in src['sequences']]
pep_msa=root/'opendde_smoke/input/pep.a3m'; pep_msa.write_text('>query\n'+pep['sequence']+'\n')
obj={'name':'c2_l14_rep0_b79','modelSeeds':[42],'sequences':[
 {'proteinChain':{'id':['A'],'sequence':rec['sequence'],'count':1,'unpairedMsaPath':str(root/'assets/unpaired.a3m')}},
 {'proteinChain':{'id':['B'],'sequence':pep['sequence'],'count':1,'unpairedMsaPath':str(pep_msa)}}],
 'covalent_bonds':[{'entity1':'2','position1':str(len(pep['sequence'])),'atom1':'C','entity2':'2','position2':'1','atom2':'N'}]}
(root/'opendde_smoke/input/c2_l14_rep0_b79.json').write_text(json.dumps([obj]))
PY
"$OD" pred -i "$ROOT/opendde_smoke/input" -o "$ROOT/opendde_smoke/output" -s 42 -e 1 -p 20 -c 4 --device cuda --need_atom_confidence true --use_template false --use_msa true
