# Cyclic peptide prediction

PdFlow preserves head-to-tail peptide bonds when a design is ingested from an
mmCIF file with a covalent `struct_conn`. It carries the closure from the
source chain through the sequence FASTA and writes it to both model inputs:
AF3 `bondedAtomPairs` and OpenDDE2 `covalent_bonds`. Gemmi is required to read
these mmCIF connections.

For a 16-residue cyclic peptide on prediction chain B, a FASTA record can also
declare the closure explicitly:

```fasta
>design_001 chain=B cyclic=B:16:C:1:N
TGEPVLIDGRWYRRSV
```

Residue positions are one-based sequence positions. The `cyclic` field format
is `chain:last_position:C:1:N`; separate multiple bonds with semicolons.
Linear designs should omit the field. This metadata is necessary: predictor
inputs made from sequence alone cannot infer a cyclic backbone reliably.

For a target whose source structure is cropped, set `targets.<name>.sequence_file`
to a FASTA record for the full prediction sequence. The target MSA query must
match that sequence; PdFlow will not silently combine a cropped structure
sequence with a full-length MSA.

To run both predictors for a campaign, configure:

```yaml
score:
  predictors: [af3, opendde2]
  binder_chain: B
  output_layout: flat
```

Use `pdflow predict --predictors af3,opendde2` when the two model environments
are available on the allocated GPU node. OpenDDE2 uses one directory batch;
AF3 uses one input-directory batch. The AF3 predictor configuration must point
to its data pipeline-disabled runner, weights, and runtime. OpenDDE2 must point
to the installed `opendde` executable and its model configuration. Review
`predictions` and the generated metrics before `pdflow finalize`; do not clean
raw outputs before summaries are complete.
