"""Read-only import of completed flat result sets. No predictor dependencies."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path


def _unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _read(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"expected a regular file: {path}")
    obj = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"expected a nonempty object: {path}")
    return obj


def _write(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _name(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"invalid archive identifier: {value!r}")
    return value


def _inside(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute() or "\\" in value:
        raise ValueError(f"expected a relative path: {value!r}")
    path = root
    for part in Path(value).parts:
        path /= part
        if part == ".." or path.is_symlink():
            raise ValueError(f"unsafe path: {value}")
    return path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory(root: Path) -> dict:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"unexpected symlink: {path}")
        if path.is_dir() or path == root / "SHA256SUMS":
            continue
        if not path.is_file():
            raise ValueError(f"unexpected file type: {path}")
        files[path.relative_to(root).as_posix()] = _sha(path)
    return files


def verify(root: Path) -> dict:
    """Check the complete file set, including summaries and terms."""
    checksum = root / "SHA256SUMS"
    if root.is_symlink() or checksum.is_symlink() or not checksum.is_file():
        raise ValueError(f"missing or unsafe checksum list: {checksum}")
    expected = {}
    for line in checksum.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        if not name or name in expected or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid checksum entry: {line!r}")
        expected[name] = digest
    actual = _inventory(root)
    for name in sorted(expected.keys() | actual.keys() | {"index.json", "summary.json", "ranking.csv"}):
        if name not in expected or expected[name] != actual.get(name):
            raise ValueError(f"archive checksum or file set mismatch: {name}")
    return {"designs": len(_read(root / "index.json")), "files_verified": len(actual)}


def _load_run(folder: Path) -> tuple[dict, dict, dict, dict]:
    index = _read(folder / "index.json")
    summary = _read(folder / "summary.json")
    designs = summary.pop("designs", None)
    if not isinstance(designs, dict):
        raise ValueError(f"missing designs in {folder}/summary.json")
    rows = {}
    path = _inside(folder, "ranking.csv")
    if not path.is_file():
        raise ValueError(f"missing ranking: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if "design" not in fields or "source" in fields or len(fields) != len(set(fields)):
            raise ValueError(f"invalid ranking columns: {path}")
        for row in reader:
            key = row["design"]
            if not key or key in rows or None in row or None in row.values():
                raise ValueError(f"invalid or duplicate ranking row: {path} {key}")
            rows[key] = row
    return index, designs, summary, rows


def _copy_pair(folder: Path, dest: Path, label: str, key: str, record: dict) -> dict:
    result = dict(record)
    for kind, suffixes in (("structure", {".pdb", ".cif", ".mmcif"}), ("confidence", {".json", ".npz"})):
        src = _inside(folder, record.get(kind))
        if src.suffix not in suffixes or not src.is_file() or not src.stat().st_size:
            raise ValueError(f"missing or invalid {kind}: {src}")
        rel = f"{kind}s/{key}__{label}{src.suffix}"
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with src.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        if _sha(target) != record.get(f"{kind}_sha256"):
            raise ValueError(f"{kind} SHA-256 mismatch: {label}/{key}")
        result[kind] = rel
    return result


def _validate_sample(record: dict, row: dict, name: str) -> None:
    samples = record.get("samples")
    best = record.get("best_sample")
    if not isinstance(samples, list) or not samples or not all(isinstance(x, dict) for x in samples):
        raise ValueError(f"missing sample data: {name}")
    ids = [x.get("sample", x.get("rank")) for x in samples]
    if (any(type(i) not in (str, int) for i in ids) or len(set(ids)) != len(ids)
            or best not in ids):
        raise ValueError(f"invalid sample IDs or selected sample: {name}")
    if any("selected" in x for x in samples):
        if [i for i, x in zip(ids, samples) if x.get("selected")] != [best]:
            raise ValueError(f"selection mismatch: {name}")
    for field in ("sample", "best_sample"):
        if field in row and row[field] != str(best):
            raise ValueError(f"ranking sample mismatch: {name}")
    for field in ("structure", "confidence", "structure_sha256", "confidence_sha256"):
        if field in row and row[field] != record.get(field):
            raise ValueError(f"ranking file mismatch: {name}/{field}")


def _build(base: Path, sources: dict, dest: Path) -> None:
    index, merged, runs = {}, {}, {}
    sequences = {}
    table = []
    cache = {}
    for label, mapping in sources.items():
        _name(label)
        if not isinstance(mapping, dict) or not mapping or (index and mapping.keys() != index.keys()):
            raise ValueError(f"source {label} needs the same nonempty set of design IDs")
        for key, location in mapping.items():
            _name(key)
            folder = _inside(base, location)
            if dest.is_relative_to(folder):
                raise ValueError(f"output overlaps an input run: {folder}")
            if folder not in cache:
                cache[folder] = _load_run(folder)
                meta = cache[folder][2]
                runs[location] = meta
                terms = _inside(folder, "TERMS_OF_USE.md")
                if terms.exists():
                    name = f"terms/{_sha(terms)}.md"
                    (dest / "terms").mkdir(exist_ok=True)
                    shutil.copyfile(terms, dest / name)
                    runs[location] = {**meta, "archived_terms": name}
            identities, records, _, rows = cache[folder]
            identity, record, row = identities.get(key), records.get(key), rows.get(key)
            if not isinstance(identity, dict) or not isinstance(record, dict) or not row:
                raise ValueError(f"incomplete record: {label}/{key}")
            if any(entry.get("design", key) != key for entry in (identity, record)):
                raise ValueError(f"design ID mismatch: {label}/{key}")
            prior = index.setdefault(key, {})
            for entry in (identity, record, row):
                seq = entry.get("sequence")
                if seq and sequences.setdefault(key, seq) != seq:
                    raise ValueError(f"sequence mismatch: {label}/{key}")
            _validate_sample(record, row, f"{label}/{key}")
            pair = _copy_pair(folder, dest, label, key, record)
            prior[label] = {"run": location, "index": identity}
            merged.setdefault(key, {})[label] = pair
            table.append({
                "source": label, **row,
                "structure": pair["structure"], "confidence": pair["confidence"],
            })
    _write(dest / "index.json", index)
    _write(dest / "summary.json", {"runs": runs, "designs": merged})
    with (dest / "ranking.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = dict.fromkeys(field for row in table for field in row)
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(table)


def archive(manifest: Path, output: Path) -> dict:
    """Publish a new archive only after all inputs and copies have passed validation."""
    spec = _read(manifest)
    sources = spec.get("sources")
    if set(spec) != {"sources"} or not isinstance(sources, dict) or not sources:
        raise ValueError("manifest requires a nonempty sources object")
    if output.exists() or output.is_symlink():
        raise ValueError(f"refusing to overwrite: {output}")
    base = manifest.resolve().parent
    output = output.resolve()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pdflow-") as tmp:
        dest = Path(tmp) / "results"
        dest.mkdir()
        _build(base, sources, dest)
        lines = [f"{digest}  {name}\n" for name, digest in _inventory(dest).items()]
        (dest / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
        report = verify(dest)
        dest.rename(output)
    return report
