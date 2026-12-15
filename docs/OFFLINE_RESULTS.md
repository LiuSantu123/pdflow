# Archiving completed results

`pdflow archive-results` combines existing flat exports, including the
HighFold4 and OpenDDE2 layouts described below. It reads local files only.
Each source keeps its own selected result and all sample metadata. The command
does not run a model, recalculate metrics, or choose a winner across sources.

## Manifest

Place a JSON manifest above the input directories. Give each source the same
set of IDs. The directory can vary by ID, so a single archive can span runs.

```json
{
  "sources": {
    "first":  {"item1": "exports/a", "item2": "exports/a"},
    "second": {"item1": "exports/b", "item2": "exports/c"}
  }
}
```

Source names and IDs start with an ASCII letter or digit and can also contain
underscores, periods and hyphens. Paths are relative to the manifest directory
for runs and to each run directory for its data files. Absolute paths, parent
traversal and symlinks in these paths are rejected.

Each run needs the following files.

- `index.json` maps each ID to its original metadata object.
- `summary.json` contains a `designs` object keyed by ID. Every selected record
  needs `structure`, `confidence`, `structure_sha256`, `confidence_sha256`,
  `best_sample` and a nonempty `samples` list. Sample IDs come from `sample`
  or `rank`. If present, the `selected` flags must agree with `best_sample`.
  The structure file ends in `.cif`, `.mmcif` or `.pdb`. The full confidence
  file ends in `.json` or `.npz`. Use lowercase hexadecimal SHA-256 digests.
- `ranking.csv` has a unique `design` column and one row per requested ID.
  The output reserves the column name `source`. When present, the sequence,
  selected sample and file references must agree with the JSON records.
- An optional `TERMS_OF_USE.md` is copied into the archive and referenced from
  the run metadata. Check applicable terms before sharing outputs.

## Create and check an archive

Use a new output directory outside the input runs. Its parent must exist.

```bash
pdflow archive-results --manifest manifest.json --output review
pdflow verify-results review
```

The importer validates the copied bytes against the input digests. It writes
the complete archive in a temporary directory beside the destination, verifies
it, then publishes it by rename. Temporary copies are removed on normal exit
or a handled error. Source directories are never moved or deleted.

- `structures/` and `confidences/` contain one pair per ID and source, named
  `<id>__<source>.<extension>`. Filename collisions fail the import.
- `index.json` stores source paths and original index entries by ID and source.
  `summary.json` preserves run metadata under `runs` and sample details under
  `designs[id][source]`. Archived file references are relative to the archive.
- `ranking.csv` contains one row for each ID and source in manifest order.
  Source-specific columns are preserved, with empty cells for absent fields.
- `SHA256SUMS` covers all other files. Verification rejects missing, changed
  or extra files and symlinks. Keep an independent copy of the checksums if
  you need to detect changes to the checksum list itself.

Only the declared data pair, index entries, summary records, ranking rows and
optional terms are imported. Extra files such as logs and separate sidecars
remain in the original directory. Verification checks file integrity and
record consistency during import. It does not assess scientific validity.
