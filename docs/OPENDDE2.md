# OpenDDE 2 prediction

`opendde2` explicitly selects the `opendde_v2` cofold model from **OpenDDE 2.0+**.
It does not change the legacy `opendde` backend. Follow the OpenDDE installation
and model-data instructions to provision the CLI and checkpoint in a separate
environment. PdFlow does not distribute the model or install its dependencies.

Copy or merge [`config/backends.opendde2.example.yaml`](../config/backends.opendde2.example.yaml)
into your local backends file. Set `binary` to the OpenDDE 2 executable and
`OPENDDE_ROOT_DIR` to the runtime data directory with `checkpoint/opendde_v2.pt`
and the `common/` data. `num_samples` controls the samples per input and
`extra_args` can set inference options such as `--step` and `--cycle`.
PdFlow manages input and output paths, the model, seed, sample count, MSA switch
and full-confidence export; do not override these options in `extra_args`.

```bash
pdflow --config /path/to/backends.yaml doctor --predictor opendde2
pdflow --config /path/to/backends.yaml run --campaign runs/my-campaign --skip-design
```

This assumes the campaign already contains designed sequences. Set
`score.predictors: [opendde2]` in its `campaign.yaml` (or include `af3` or
`esmfold2_overlay` in the same predictor list for a consensus screen). Set
`score.binder_chain` to the designed chain ID for target–binder summaries, and
`score.tmol: false` unless you also configured tmol. The CLI calls `opendde pred`
once per input directory, preserves each design's chain IDs and uses the JSON
`modelSeeds` value. With `use_msa: true`, `targets.<target>.msa` supplies a local
unpaired A3M; chains without one get a query-only A3M rather than triggering a
search. Set `use_msa: false` to disable MSA features. To cap alignment depth,
set `max_msa_sequences` to keep the first N A3M records (including the query)
without changing the original alignment. This does not cap token length or
pair-attention memory: longer complexes may also require the optional official
OpenDDE GPU kernels. AF3 mmCIF template mappings are not passed to OpenDDE 2.

PdFlow pairs each sample CIF with its native summary and full confidence data.
It computes standard Dunbrack ipSAE (default primary PAE cutoff 10 Å) from the
explicit OpenDDE atom-to-token and chain mapping. Native sample rank 0 is the
best OpenDDE 2 sample; `score.rank_by: ipsae` ranks designs, not diffusion
samples. Completed runs write flat `structures/` and `confidences/` folders
with one winning CIF and full confidence file per design, and summarize all
samples in `summary.json` alongside `designs.csv` and `ranking.csv`. Pending,
missing or unmappable samples prevent cleanup. `--keep-intermediates` retains
the transient batch outputs for debugging.
