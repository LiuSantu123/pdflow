from __future__ import annotations

import json
from pathlib import Path
from subprocess import CompletedProcess

import numpy as np
import pytest
from biotite.structure import AtomArray

from pdflow import aggregate, campaign, opendde2, predict, structures


def test_opendde2_batch_preserves_seeds_and_checks_each_output(tmp_path, monkeypatch):
    alignment = tmp_path / "target.a3m"
    alignment.write_text(">target\nAC\nDE\n>homolog\nAC-E\n>drop\nACDA\n")
    jobs = [
        predict.Job(name, [predict.Chain("C", sequence="ACDE", msa=str(alignment)),
                           predict.Chain("B", sequence="AGST")], seed)
        for name, seed in (("design_one", 41), ("design_two", 42))
    ]
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        inputs = Path(command[command.index("--input") + 1])
        assert inputs.is_dir() and len(list(inputs.glob("*.json"))) == 2
        assert command[command.index("--model_name") + 1] == "opendde_v2"
        assert command[command.index("--need_atom_confidence") + 1] == "true"
        output = Path(command[command.index("--out_dir") + 1])
        copied_msas = []
        for job in jobs:
            record, = json.loads((inputs / f"{job.name}.json").read_text())
            assert record["modelSeeds"] == [job.seed]
            target, binder = (entry["proteinChain"] for entry in record["sequences"])
            assert target["id"] == ["C"]
            copied_msa = Path(target["unpairedMsaPath"])
            assert copied_msa.read_text() == ">target\nAC\nDE\n>homolog\nAC-E\n"
            copied_msas.append(copied_msa)
            assert binder["id"] == ["B"]
            assert Path(binder["unpairedMsaPath"]).read_text() == ">query\nAGST\n"
            folder = output / job.name / f"seed_{job.seed}" / "predictions"
            folder.mkdir(parents=True)
            files = opendde2.sample_files(folder, job.name, 0)
            for path in files if job.name == "design_one" else files[:2]:
                path.write_text("test")
        assert copied_msas[0] == copied_msas[1]
        return CompletedProcess(command, 0)

    monkeypatch.setattr(predict, "run_command", fake_run)
    backend = {"binary": "opendde", "num_samples": 1, "max_msa_sequences": 2}
    results = predict.run_jobs({"predictors": {"opendde2": backend}},
                               jobs, ["opendde2"], tmp_path / "predictions")
    assert len(calls) == 1
    assert [row["returncode"] for row in results] == [0, -1]
    assert "Incomplete OpenDDE 2 sample set" in results[1]["error"]


def test_opendde2_scores_exact_samples_and_retains_native_best(tmp_path):
    campaign.init_campaign(tmp_path)
    (tmp_path / "campaign.yaml").write_text(
        "score:\n  predictors: [opendde2]\n  binder_chain: B\n  rank_by: ipsae\n  tmol: false\n"
    )
    (tmp_path / "sequences" / "design.fasta").write_text(">target chain=C\nAG\n>binder chain=B\nST\n")
    status_dir = tmp_path / "predictions" / "design" / "opendde2"
    output = status_dir / "output"
    output.mkdir(parents=True)
    (status_dir / "status.json").write_text(json.dumps({"returncode": 0, "num_samples": 2}))
    array = AtomArray(4)
    array.coord = np.array([[0., 0., 0.], [4., 0., 0.], [0., 4., 0.], [4., 4., 0.]])
    array.chain_id = np.array(["C", "C", "B", "B"])
    array.res_id = np.array([1, 2, 1, 2])
    array.res_name = np.array(["ALA", "GLY", "SER", "THR"])
    array.atom_name = np.array(["CA"] * 4)
    array.element = np.array(["C"] * 4)
    for rank, error in enumerate((3., 1.)):
        structure, summary, confidence = opendde2.sample_files(output, "design", rank)
        structures.save_structure_file(structure, array)
        summary.write_text(json.dumps({"iptm": 0.7 + rank / 10, "ptm": 0.8}))
        confidence.write_text(json.dumps({
            "atom_to_token_idx": [2, 3, 0, 1], "token_asym_id": [0, 0, 1, 1],
            "atom_plddt": [0.8] * 4,
            "token_pair_pae": (np.full((4, 4), error) - error * np.eye(4)).tolist(),
        }))
    scored, = aggregate.score_campaign(tmp_path, {})
    assert scored["best_model_rank"] == 0
    first, second = scored["models"]
    assert first["ipsae_best_target_binder"] == pytest.approx(0.1)
    assert second["ipsae_best_target_binder"] == pytest.approx(0.5)
    second_confidence = opendde2.sample_files(output, "design", 1)[2]
    original = second_confidence.read_bytes()
    second_confidence.unlink()
    aggregate.score_campaign(tmp_path, {})
    incomplete = aggregate.finalize(tmp_path, {}, clean=True)
    assert not incomplete["complete"] and not incomplete["cleaned"] and output.is_dir()
    second_confidence.write_bytes(original)
    aggregate.score_campaign(tmp_path, {})
    first_paths = [opendde2.sample_files(output, "design", 0)[index].read_bytes() for index in (0, 2)]
    published = aggregate.finalize(tmp_path, {}, clean=True)
    assert published["cleaned"] and published["complete"]
    assert (tmp_path / "structures" / "design_model.cif").read_bytes() == first_paths[0]
    assert (tmp_path / "confidences" / "design_confidences.json").read_bytes() == first_paths[1]
    assert not (tmp_path / "predictions").exists()
    assert not (tmp_path / "_archive").exists()
