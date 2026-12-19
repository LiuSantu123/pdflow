"""Validate HighFold4 inputs before inference (run inside the highfold4 conda env).

usage: hf4_check.py <input_dir> <index.json>
"""
import json
import sys
from pathlib import Path

from alphafold3.common import folding_input

directory = Path(sys.argv[1]).resolve()
index = json.loads(Path(sys.argv[2]).read_text())
jobs = list(folding_input.load_fold_inputs_from_dir(directory))
assert len(jobs) == len(index), (len(jobs), len(index))
assert {j.name for j in jobs} == {k.lower() for k in index}, 'name mismatch'
for job in jobs:
    receptor, peptide = job.chains
    rec = index[next(k for k in index if k.lower() == job.name)]
    assert receptor.sequence == json.loads((Path(__file__).resolve().parent / 'assets/source.json').read_text())['sequence']
    assert len(receptor.templates) == 4 and receptor.unpaired_msa and receptor.paired_msa
    assert peptide.sequence == rec['sequence'] and len(peptide.sequence) >= 8
    bonds = job.bonded_atom_pairs
    assert bonds and len(bonds) == 1, 'head-tail bond missing'
    assert sorted(bonds[0]) == [('B', 1, 'N'), ('B', len(peptide.sequence), 'C')], 'unexpected bond'
print('HF4 inputs validated', len(jobs), flush=True)
