import csv
import hashlib
import json

import pytest

from pdflow import result_archive
from pdflow.cli import main


def write(path, obj):
    path.write_text(json.dumps(obj))


def read(path):
    return json.loads(path.read_text())


@pytest.fixture
def manifest(tmp_path):
    mapping = {}
    for label in ("first", "second"):
        mapping[label] = {}
        for n, key in enumerate(("item2", "item1")):
            run = f"{label}-{n}"
            mapping[label][key] = run
            d = tmp_path / run
            d.mkdir()
            write(d / "index.json", {key: {"design": key, "sequence": "TEST"}})
            record = {"best_sample": 1}
            if label == "first":
                record["samples"] = [{"rank": 0}, {"rank": 1}]
            else:
                record["samples"] = [{"sample": i, "selected": i == 1} for i in range(2)]
                (d / "TERMS_OF_USE.md").write_text("test terms")
            for kind, ext in (("structure", ".cif"), ("confidence", ".json")):
                path = d / (kind + ext)
                write(path, [key, label, kind])
                record[kind] = path.name
                record[kind + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            write(d / "summary.json", {"predictor": label, "designs": {key: record}})
            (d / "ranking.csv").write_text(f"design,best_sample,{label}_field\n{key},1,original\n")
    path = tmp_path / "manifest.json"
    write(path, {"sources": mapping})
    return path


def test_offline_roundtrip(manifest, tmp_path):
    out = tmp_path / "merged"
    assert main(["archive-results", "--manifest", str(manifest), "--output", str(out)]) == 0
    assert main(["verify-results", str(out)]) == 0
    assert result_archive.verify(out) == {"designs": 2, "files_verified": 12}
    assert len(list((out / "terms").iterdir())) == 1
    summary = read(out / "summary.json")
    assert len(summary["runs"]) == 4
    assert len(list((out / "structures").glob("*.cif"))) == 4
    assert len(list((out / "confidences").glob("*.json"))) == 4
    with (out / "ranking.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for row in rows:
        key, label = row["design"], row["source"]
        item = summary["designs"][key][label]
        assert row[label + "_field"] == "original"
        source = tmp_path / read(out / "index.json")[key][label]["run"]
        original = read(source / "summary.json")["designs"][key]
        assert item["samples"] == original["samples"]
        for field in ("structure", "confidence"):
            assert row[field] == item[field]
            assert (out / item[field]).read_bytes() == (source / original[field]).read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        result_archive.archive(manifest, out)


@pytest.mark.parametrize("issue", [
    "checksum", "missing", "mismatch", "traversal", "symlink", "missing_id", "duplicate_id",
    "bad_selection", "bad_ranking", "unsafe_id", "duplicate_csv", "overlap", "missing_samples",
])
def test_failure_does_not_publish_or_modify_inputs(manifest, tmp_path, issue):
    folder = tmp_path / "second-1"
    out = tmp_path / "merged"
    path = folder / "summary.json"
    summary = read(path)
    record = summary["designs"]["item1"]
    if issue == "checksum":
        (folder / "structure.cif").write_bytes(b"changed")
    elif issue == "missing":
        (folder / "confidence.json").unlink()
    elif issue == "mismatch":
        write(folder / "index.json", {"item1": {"sequence": "different"}})
    elif issue == "traversal":
        record["structure"] = "../second-1/structure.cif"
    elif issue == "symlink":
        (folder / "link").symlink_to(folder, target_is_directory=True)
        record["structure"] = "link/structure.cif"
    elif issue == "missing_id":
        spec = read(manifest)
        del spec["sources"]["second"]["item1"]
        write(manifest, spec)
    elif issue == "duplicate_id":
        (folder / "index.json").write_text('{"item1": {}, "item1": {}}')
    elif issue == "bad_selection":
        record["samples"][0]["selected"] = True
    elif issue == "bad_ranking":
        (folder / "ranking.csv").write_text("design,sample\nitem1,0\n")
    elif issue == "unsafe_id":
        write(manifest, {"sources": {"../first": {"item1": "second-1"}}})
    elif issue == "duplicate_csv":
        (folder / "ranking.csv").write_text("design\nitem1\nitem1\n")
    elif issue == "overlap":
        out = folder / "merged"
    elif issue == "missing_samples":
        del record["samples"]
    write(path, summary)

    def snapshot():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = snapshot()
    with pytest.raises(ValueError):
        result_archive.archive(manifest, out)
    assert snapshot() == before
    assert not out.exists()
    assert not list(tmp_path.rglob(".pdflow-*"))


@pytest.mark.parametrize("change", ["missing", "extra", "tampered", "symlink"])
def test_verify_detects_changes(manifest, tmp_path, change):
    out = tmp_path / "merged"
    result_archive.archive(manifest, out)
    if change == "missing":
        (out / "index.json").unlink()
    elif change == "extra":
        (out / "undeclared").touch()
    elif change == "tampered":
        (out / "ranking.csv").write_text("changed")
    else:
        (out / "link").symlink_to(manifest)
    assert main(["verify-results", str(out)]) == 2
