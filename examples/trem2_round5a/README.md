# TREM2 cyclic-peptide workflow

This directory is a reproducible, small-input snapshot of the TREM2 cyclic-peptide campaign used for the Round 5a smoke and screening workflow.

The workflow is RFdiffusion4/RFD4 generation followed by OpenDDE2 and the local HighFold4 head-to-tail-bond adapter. The receptor is full-length human TREM2 (Q9NZC2, 230 aa). The designed peptide is chain B and is connected with the explicit backbone bond `B:last:C` to `B:1:N` in the OpenDDE2 and HighFold4 inputs.

## Bundled inputs

- `assets/source.json` records the receptor sequence and MSA provenance.
- `assets/wt.fasta` is the receptor sequence used by the RFD4 setup.
- `assets/unpaired.a3m` contains the 512-sequence OpenDDE2 MSA.
- `assets/hf4/paired.a3m` and `assets/hf4/unpaired.a3m` contain the 512-sequence HighFold4 MSAs.
- `assets/hf4/templates.json` and `assets/hf4/templates/` contain the four 7JG2-derived receptor template mappings used by HighFold4.
- The four CIF files are the C1_L14, C1_L16, C2_L14 and C3_L14 RFD4 input backbones.

The template mappings are useful for the HighFold4 path. OpenDDE2 receives the unpaired MSA and does not consume AF3 template mappings in this workflow.

## F101 notes

F101 is an RTX 3090 node in the `nitrogen` partition. Submit GPU jobs with `--qos=normal`, `--gres=gpu:1`, `--cpus-per-task=8` and an explicit memory request. The bundled `run_hf4.sh` still points at the original local HighFold4 installation. On F101, install the adapter into a dedicated environment and set `HF4_ENV` and `HF4_MODEL_DIR` in a site wrapper after checking the local AF3 model and database paths. Do not copy model weights into this repository.

Run the validation-only checks before any production job:

```bash
python -m pytest -q
python examples/trem2_round5a/status.py --help
```

The scripts in this snapshot are the campaign-specific orchestration layer. They intentionally do not include generated structures, confidence files, job outputs, or private scheduler logs.

