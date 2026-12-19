from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import numpy as np
import pytest
import yaml
from biotite.structure import AtomArray

from pdflow import aggregate, metrics, predict, setup, structures
from pdflow.cli import main
from pdflow.naming import format_header, parse_header, read_fasta, write_fasta
from pdflow.predict import build_job, write_af3_json, write_af3like_json, write_boltz_yaml


def _write_two_chain_pdb(path: Path) -> None:
    array = AtomArray(4)
    array.coord = np.array(
        [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [20.0, 0.0, 0.0], [23.8, 0.0, 0.0]]
    )
    array.chain_id = np.array(["A", "A", "B", "B"])
    array.res_id = np.array([1, 2, 1, 2])
    array.res_name = np.array(["ALA", "GLY", "SER", "THR"])
    array.atom_name = np.array(["CA", "CA", "CA", "CA"])
    array.element = np.array(["C", "C", "C", "C"])
    array.hetero = np.array([False, False, False, False])
    structures.save_structure_file(path, array)


def test_header_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "x.fasta"
    write_fasta(
        path,
        [(format_header("seq1|A", chain="A", backbone="bb1", designer="rfd4"), "ACDE")],
    )
    header, sequence = read_fasta(path)[0]
    assert sequence == "ACDE"
    parsed = parse_header(header)
    assert parsed["id"] == "seq1|A"
    assert parsed["backbone"] == "bb1"
    assert parsed["designer"] == "rfd4"


def test_build_job_replaces_trimmed_target(tmp_path: Path) -> None:
    _write_two_chain_pdb(tmp_path / "full.cif")
    (tmp_path / "target.a3m").write_text(">query\nST\n")
    sequence_path = tmp_path / "seq.fasta"
    write_fasta(
        sequence_path,
        [
            (format_header("seq|A", chain="A", backbone="bb"), "ACDE"),
            (format_header("seq|B", chain="B", backbone="bb"), "ST"),
        ],
    )
    campaign = {
        "targets": {
            "T1": {
                "full": "full.cif",
                "msa": "target.a3m",
                "design_chain": "B",
                "predict_chain": "B",
            }
        }
    }
    job = build_job(sequence_path, campaign, tmp_path, tmp_path / "job")
    assert [chain.id for chain in job.chains] == ["A", "B"]
    target = job.chains[1]
    assert target.sequence == "ST"
    assert target.msa == str((tmp_path / "target.a3m").resolve())


def test_input_writers(tmp_path: Path) -> None:
    _write_two_chain_pdb(tmp_path / "full.cif")
    (tmp_path / "target.a3m").write_text(">query\nST\n>hit\nSaS\n")
    (tmp_path / "template.cif").write_text("data_test\n")
    sequence_path = tmp_path / "seq.fasta"
    write_fasta(
        sequence_path,
        [
            (format_header("seq|A", chain="A"), "ACDE"),
            (format_header("seq|B", chain="B"), "ST"),
        ],
    )
    campaign = {
        "targets": {
            "T1": {
                "full": "full.cif",
                "msa": "target.a3m",
                "templates": [{"mmcifPath": "template.cif", "queryIndices": [0], "templateIndices": [1]}],
                "design_chain": "B",
                "predict_chain": "B",
            }
        }
    }
    job = build_job(sequence_path, campaign, tmp_path, tmp_path / "job")

    af3 = write_af3_json(job, tmp_path / "af3.json")
    binder, target = [entry["protein"] for entry in json.loads(af3.read_text())["sequences"]]
    assert binder["templates"] == []
    assert target["unpairedMsa"] == (tmp_path / "target.a3m").read_text()
    assert target["templates"] == [{"mmcif": "data_test\n", "queryIndices": [0], "templateIndices": [1]}]

    boltz = write_boltz_yaml(job, tmp_path / "boltz.yaml", tmp_path / "boltz_msa")
    boltz_text = boltz.read_text()
    assert "msa:" in boltz_text
    assert (tmp_path / "boltz_msa" / "A.a3m").is_file()

    protenix = write_af3like_json(job, tmp_path / "protenix.json", tmp_path / "msa")
    protenix_text = protenix.read_text()
    assert "precomputed_msa_dir" in protenix_text
    assert (tmp_path / "msa" / "B" / "non_pairing.a3m").is_file()


def test_af3_rejects_mismatched_msa(tmp_path: Path) -> None:
    msa = tmp_path / "target.a3m"
    msa.write_text(">query\nAS\n")
    job = predict.Job("demo", [predict.Chain("A", sequence="ST", msa=str(msa))])
    with pytest.raises(ValueError, match="query must match chain A"):
        write_af3_json(job, tmp_path / "af3.json")


def test_cyclic_bond_is_preserved_in_af3_and_opendde2_inputs(tmp_path: Path) -> None:
    fasta = tmp_path / "cyclic.fasta"
    write_fasta(fasta, [(">cyclic chain=B cyclic=B:16:C:1:N", "TGEPVLIDGRWYRRSV")])
    job = build_job(fasta, {}, tmp_path, tmp_path)
    af3_path = write_af3_json(job, tmp_path / "af3.json")
    af3 = json.loads(af3_path.read_text())
    assert af3["bondedAtomPairs"] == [[
        {"chain_id": "B", "res_id": 16, "atom_name": "C"},
        {"chain_id": "B", "res_id": 1, "atom_name": "N"},
    ]]

    from pdflow.opendde2 import write_input

    opendde_path = tmp_path / "opendde.json"
    write_input(job, opendde_path, None)
    opendde = json.loads(opendde_path.read_text())[0]
    assert opendde["covalent_bonds"] == [{
        "entity1": "1", "position1": "16", "atom1": "C",
        "entity2": "1", "position2": "1", "atom2": "N",
    }]


def test_af3_runs_once_for_input_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    jobs = [predict.Job(name, [predict.Chain("A", sequence="ST")]) for name in ("one", "two")]
    cfg = {"predictors": {"af3": {"python": "python", "script": "af3.py", "model_dir": "weights"}}}
    calls = []

    def fake_launcher(command, *, env, log_path):
        calls.append(command)
        inputs = Path(command[command.index("--input_dir") + 1])
        output = Path(command[command.index("--output_dir") + 1])
        assert {path.stem for path in inputs.glob("*.json")} == {"one", "two"}
        result_dir = output / "one"
        result_dir.mkdir(parents=True)
        for suffix in ("model.cif", "confidences.json", "summary_confidences.json"):
            (result_dir / f"one_{suffix}").touch()
        return CompletedProcess(command, 1)

    monkeypatch.setattr(predict, "run_command", fake_launcher)
    first, second = predict.run_jobs(cfg, jobs, ["af3"], tmp_path / "predictions")
    assert len(calls) == 1
    assert first["returncode"] == 0 and Path(first["output"]).name == "one"
    assert second["returncode"] == 1 and "Missing completed AF3 output" in second["error"]


def test_nucleic_acid_target(tmp_path: Path) -> None:
    array = AtomArray(4)
    array.coord = np.array(
        [[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [20.0, 0.0, 0.0], [23.8, 0.0, 0.0]]
    )
    array.chain_id = np.array(["A", "A", "B", "B"])
    array.res_id = np.array([1, 2, 1, 2])
    array.res_name = np.array(["ALA", "GLY", "DA", "DC"])
    array.atom_name = np.array(["CA", "CA", "P", "P"])
    array.element = np.array(["C", "C", "P", "P"])
    array.hetero = np.array([False, False, False, False])
    structures.save_structure_file(tmp_path / "dna.cif", array)
    sequence_path = tmp_path / "seq.fasta"
    write_fasta(sequence_path, [(format_header("seq|A", chain="A"), "AG")])
    campaign = {
        "targets": {
            "T1": {
                "full": "dna.cif",
                "design_chain": "B",
                "predict_chain": "B",
            }
        }
    }
    job = build_job(sequence_path, campaign, tmp_path, tmp_path / "job")
    assert job.chains[1].kind == "dna"
    assert job.chains[1].sequence == "AC"
    af3_text = write_af3_json(job, tmp_path / "af3.json").read_text()
    assert '"dna"' in af3_text
    assert "dnaSequence" in write_af3like_json(
        job, tmp_path / "p.json", tmp_path / "msa"
    ).read_text()


def test_usalign_parser() -> None:
    text = "Aligned length= 125, RMSD=   1.25, Seq_ID=n_identical/n_aligned= 0.5\nTM-score= 0.81234 (normalized by length of Structure_1: L=125, d0=4.14)"
    parsed = metrics._parse_usalign_output(text)
    assert parsed["rmsd"] == pytest.approx(1.25)
    assert parsed["tm_score"] == pytest.approx(0.81234)


def test_physchem_and_low_complexity() -> None:
    values = metrics.physchem("ACDEFGHIKLMNPQRSTVWY")
    assert values["length"] == 20
    assert values["molecular_weight_kda"] > 2
    assert 0 <= values["low_complexity_fraction"] <= 1


def test_discover_models_prefers_per_sample(tmp_path: Path) -> None:
    root = tmp_path / "out"
    sample = root / "job" / "seed-1_sample-0"
    sample.mkdir(parents=True)
    (root / "job" / "job_model.cif").write_text("data_x\n")
    (sample / "job_seed-1_sample-0_model.cif").write_text("data_x\n")
    artifacts = metrics.discover_models("af3", root)
    assert len(artifacts) == 1
    assert artifacts[0].structure.parent.name == "seed-1_sample-0"


def test_setup_materializes_native_profile(tmp_path: Path) -> None:
    values = setup.default_values()
    values.update(
        {
            "HOME": str(tmp_path),
            "CONDA_BASE": str(tmp_path / "conda"),
            "MODEL_ROOT": str(tmp_path / "models"),
            "KIT_ROOT": str(tmp_path / "kit"),
            "AF3_ROOT": str(tmp_path / "af3"),
            "USALIGN": "USalign",
        }
    )
    dest = tmp_path / "backends.yaml"
    setup.materialize_profile("native", dest, values, force=True)
    text = dest.read_text()
    for key in setup.TOKENS:
        assert f"__{key}__" not in text
    data = yaml.safe_load(text)
    assert "predictors" in data
    assert data["predictors"]["esmfold2_overlay"]["enabled"] is False


def test_esmfold2_overlay_is_disabled_by_default(tmp_path: Path) -> None:
    job = predict.Job("demo", [predict.Chain("A", sequence="ACDE")])
    result = predict.run_esmfold2_overlay(job, tmp_path, {})
    assert result["returncode"] == 0
    assert "disabled" in result["skipped"]


def test_esmfold2_groups_identical_target_chains_without_copying_binder_msa(tmp_path: Path) -> None:
    msa = tmp_path / "target.a3m"
    msa.write_text(">query\nST\n>hit\nSaS\n")
    job = predict.Job("demo", [
        predict.Chain("A", sequence="ST", msa=str(msa), templates=[{"mmcif": "test"}]),
        predict.Chain("B", sequence="ST", msa=str(msa)),
        predict.Chain("C", sequence="ST"),
    ])
    predict._write_esmfold2_input(job, tmp_path)
    first, second = json.loads((tmp_path / "demo.json").read_text())["proteins"]
    assert first["chains"] == ["A", "B"]
    assert (tmp_path / first["msa"]).read_bytes() == msa.read_bytes()
    assert "templates" not in first
    assert second == {"sequence": "ST", "chains": ["C"]}
    job.chains.append(predict.Chain("B", sequence="AG"))
    with pytest.raises(ValueError, match="unique chain IDs"):
        predict._write_esmfold2_input(job, tmp_path)


def test_esmfold2_reads_chain_pair_matrix_with_reported_order(tmp_path: Path) -> None:
    reference = tmp_path / "structure.pdb"
    _write_two_chain_pdb(reference)
    confidence = tmp_path / "confidence.npz"
    np.savez(confidence, pae=np.full((4, 4), 1.0), plddt=np.full(4, 80.0),
             token_chain_ids=np.array(["B", "B", "A", "A"]),
             pair_chains_iptm=np.array([[0.9, 0.3], [0.4, 0.8]]))
    artifact = metrics.ModelArtifact("esmfold2_overlay", reference, pae_files=[confidence],
        plddt_files=[confidence], summary={"chain_order": ["B", "A"], "iptm": 0.95}, full_confidence=confidence)
    result = metrics.score_model(artifact, {}, None, [], binder_chain="B")
    assert result["iptm"] == 0.95
    assert result["chain_pairs"]["A|B"]["iptm"] == 0.4
    assert result["chain_pairs"]["A|B"]["iptm_reverse"] == 0.3
    assert result["iptm_best_target_binder"] == 0.4


def test_flat_screen_requires_both_backends_and_keeps_selected_confidence(tmp_path: Path) -> None:
    (tmp_path / "campaign.yaml").write_text(
        "score:\n  predictors: [af3, esmfold2_overlay]\n  output_layout: flat\n"
    )
    write_fasta(tmp_path / "sequences" / "one.fasta", [(">one chain=A", "AG")])
    raw = tmp_path / "predictions"

    def write_score(name, rank, iptm, conf_format):
        folder = raw / "one" / name
        folder.mkdir(parents=True)
        cif = folder / "model.cif"
        _write_two_chain_pdb(cif)
        confidence = folder / f"conf.{conf_format}"
        confidence.write_bytes(b"test-confidence")
        data = {"sequence_id": "one", "backbone_id": "", "designer": "", "method": "",
                "predictor": name, "models": [{"model_rank": 0, "structure": str(cif),
                    "confidence": str(confidence), "ranking_score": rank, "iptm_best_target_binder": iptm,
                    "rank_by": "composite", "ipsae_pae_cutoff": 10., "ipsae_report_cutoffs": [10., 15., 20.],
                    "ipsae_best_target_binder_by_cutoff": {"10": None, "15": None, "20": None}}]}
        (folder / "scores.json").write_text(json.dumps(data))

    write_score("af3", 0.2, 0.3, "json")
    assert not aggregate.finalize(tmp_path, {})["complete"]
    assert raw.is_dir()
    assert not (tmp_path / "structures").exists()
    write_score("esmfold2_overlay", 0.8, 0.7, "npz")
    assert aggregate.finalize(tmp_path, {})["cleaned"]
    assert not raw.exists()
    assert not (tmp_path / "_archive").exists()
    doc = json.loads((tmp_path / "summary.json").read_text())["designs"]["one"]
    assert doc["consensus_min_target_binder_iptm"] == 0.3
    assert set(doc["predictions"]) == {"af3", "esmfold2_overlay"}
    assert doc["best"]["predictor"] == "esmfold2_overlay"
    assert sorted(p.name for p in (tmp_path / "structures").iterdir()) == ["one_model.cif"]
    assert sorted(p.name for p in (tmp_path / "confidences").iterdir()) == ["one_confidences.npz"]


def test_esmfold2_overlay_batches_scores_and_retains_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "kit"
    script = repo / "scripts" / "esmfold2_50.sh"
    script.parent.mkdir(parents=True)
    script.touch()
    weights = tmp_path / "weights"
    weights.mkdir()
    config = tmp_path / "backends.yaml"
    config.write_text(yaml.safe_dump({"predictors": {"esmfold2_overlay": {
        "enabled": True,
        "repo": str(repo),
        "env": {"ESMFOLD2_WEIGHTS": str(weights), "ESMFOLD2_ESMC": str(weights)},
    }}}))
    root = tmp_path / "campaign"
    args = ["--config", str(config)]
    campaign_args = ["--campaign", str(root)]
    assert main([*args, "new", *campaign_args]) == 0
    (root / "campaign.yaml").write_text("score:\n  predictors: [esmfold2_overlay]\n  tmol: false\n")
    for name in ("toy", "toy_next", "toy_failure"):
        write_fasta(root / "sequences" / f"{name}.fasta", [(f">{name} chain=B", "ST")])

    reference = tmp_path / "reference.pdb"
    _write_two_chain_pdb(reference)
    array = structures.load_structure_file(reference)
    array = array[array.chain_id == "B"]
    invocations: list[Path] = []

    def fake_launcher(command, *, env, log_path):
        assert Path(command[1]) == script
        assert env["ESMFOLD2_WEIGHTS"] == str(weights)
        inputs, output = map(Path, command[2:4])
        invocations.append(output)
        assert {p.stem for p in inputs.glob("*.json")} == {"toy", "toy_next", "toy_failure"}
        for path in inputs.glob("*.json"):
            assert json.loads(path.read_text()) == {"proteins": [{"sequence": "ST", "chains": ["B"]}]}

        (output / "structures").mkdir(parents=True)
        (output / "confidences").mkdir()
        rows = [{"design": "toy_failure", "status": "oom", "error": "test failure"}]
        for name, ptm in (("toy", 0.7), ("toy_next", 0.8)):
            structures.save_structure_file(output / "structures" / f"{name}_model.cif", array)
            np.savez(
                output / "confidences" / f"{name}_confidences.npz",
                pae=np.full((2, 2), 2.0), plddt=np.full(2, ptm),
            )
            rows.append({"design": name, "status": "ok", "ptm": ptm})
        (output / "summary.json").write_text(json.dumps({"results": rows}))
        (output / "ranking.csv").write_text("design,ptm\ntoy_next,0.8\ntoy,0.7\n")
        (output / "index.json").write_text("{}")
        return CompletedProcess(command, 1)

    monkeypatch.setattr(predict, "run_command", fake_launcher)
    assert main([*args, "predict", *campaign_args]) == 1
    assert len(invocations) == 1
    assert main([*args, "score", *campaign_args]) == 0
    for name, ptm in (("toy", 0.7), ("toy_next", 0.8)):
        scores = root / "predictions" / name / "esmfold2_overlay" / "scores.json"
        models = json.loads(scores.read_text())["models"]
        assert len(models) == 1
        assert models[0]["ptm"] == pytest.approx(ptm)
        assert models[0]["mean_plddt"] == pytest.approx(ptm * 100)
        assert models[0]["mean_pae"] == pytest.approx(2.0)
    failed = root / "predictions" / "toy_failure" / "esmfold2_overlay" / "scores.json"
    assert json.loads(failed.read_text())["error"] == "test failure"

    assert main([*args, "finalize", *campaign_args]) == 0
    output = invocations[0]
    assert (output / "confidences" / "toy_confidences.npz").is_file()
    assert (output / "structures" / "toy_next_model.cif").is_file()
    for name in ("summary.json", "ranking.csv", "index.json"):
        assert (output / name).is_file()
