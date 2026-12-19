# F101 installation and smoke-test checklist

The login node must not be used for CUDA inference. Allocate a GPU through Slurm on F101.

1. Verify the existing shared environments and model locations on the allocated node.
2. Create a dedicated environment for the HighFold4 adapter using the repository's AF3-compatible Python and JAX dependencies.
3. Install the HighFold4 adapter source from the pinned local adapter commit recorded in the TREM2 project memory. Keep the environment separate from the shared `af3` environment.
4. Run the input validator on one receptor and one peptide. Confirm that four templates, the 512-sequence MSA, and one B-chain head-to-tail bond are present.
5. Run one RFD4 design, one OpenDDE2 prediction and one HighFold4 prediction. Record GPU name, driver, CUDA, environment paths and model/database paths in the smoke directory.
6. Compare the resulting OpenDDE2 and HighFold4 JSON/CIF schema against the Round 5a validator before submitting a larger test.

The HighFold4 adapter needs the AF3 model directory and database. The adapter cannot be considered installed until a GPU smoke completes with `--use_bonds=true`. A successful import or `--help` output is insufficient.

