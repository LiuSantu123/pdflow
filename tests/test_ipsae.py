from __future__ import annotations

import csv
import json

import numpy as np
import pytest
from biotite.structure import AtomArray

from pdflow import aggregate, ipsae, metrics, structures
from pdflow.naming import write_fasta


def _make_structure(chains: list[str]) -> AtomArray:
    array = AtomArray(len(chains))
    array.coord = np.array([[600.0 * i, 0, 0] for i in range(len(chains))])
    array.chain_id = np.array(chains)
    array.res_id = np.ones(len(chains), dtype=int)
    array.res_name[:] = "ALA"
    array.atom_name[:] = "CA"
    array.element[:] = "C"
    return array


def test_directional_ipsae_is_strictly_pae_masked() -> None:
    pae = np.zeros((4, 4))
    pae[:2, 2:] = [[1, 10], [3, 4]]
    pae[2:, :2] = [[20, 20], [0, 10]]
    pair = ipsae.score_pairs(pae, {"A": [0, 1], "B": [2, 3]})["A", "B"]
    assert pair["ipsae"] == 1.0
    f, r = pair["directions"]["A->B"], pair["directions"]["B->A"]
    assert f["ipsae"] == 0.5
    assert f["n0res"] == 1 and f["n0dom"] == 4 and f["n0chn"] == 4
    assert r["ipsae"] == 1.0 and r["n0dom"] == 2 and r["aligned_token_index"] == 3
    assert f["d0res"] == r["d0res"] == 1.0
    # Strict < cutoff: 10 is excluded even when it is the only PAE value.
    p = ipsae.score_pairs(np.full((4, 4), 10.0), {"A": [0, 1], "B": [2, 3]})["A", "B"]
    assert p["ipsae"] == p["ipsae_d0chn"] == p["ipsae_d0dom"] == 0.0
    assert p["directions"]["A->B"]["aligned_token_index"] is None


def test_d0_variants_follow_upstream_v4() -> None:
    # Enough accepted partners for d0res to differ from the minimum.
    pae = np.full((62, 62), 20.0)
    pae[0, 31:58] = 1.0
    pae[1, -1] = 1.0
    p = ipsae.score_pairs(pae, {"A": list(range(31)), "B": list(range(31, 62))})["A", "B"]
    f = p["directions"]["A->B"]
    assert (f["n0res"], f["n0dom"], f["n0chn"]) == (27, 30, 62)
    d0 = 1.24 * (27 - 15) ** (1 / 3) - 1.8
    assert f["d0res"] == pytest.approx(d0)
    assert f["ipsae"] == pytest.approx(1 / (1 + 1 / d0**2))
    assert f["ipsae"] < f["ipsae_d0dom"] < f["ipsae_d0chn"]
    nucleic = ipsae.score_pairs(pae, {"A": list(range(31)), "B": list(range(31, 62))},
                                nucleic_acid_chains=frozenset({"B"}))["A", "B"]
    assert nucleic["ipsae"] == pytest.approx(0.8)


def test_multiple_cutoffs_recompute_directional_scores_independently() -> None:
    pae = np.full((3, 3), 30.0)
    pae[0, 1:] = [15.0, 20.0]
    pae[1, 0] = 13.0
    chains = {"A": [0], "B": [1, 2]}
    result = ipsae.score_pairs_by_cutoff(pae, chains, (10, 15, 20))
    for cutoff, pairs in result.items():
        assert pairs == ipsae.score_pairs(pae, chains, cutoff)
        assert pairs["A", "B"]["directions"]["A->B"]["n0res"] == (1 if cutoff == 20 else 0)
    assert result[10]["A", "B"]["ipsae"] == 0
    assert result[15]["A", "B"]["ipsae"] == pytest.approx(1 / (1 + 13**2))
    assert result[20]["A", "B"]["directions"]["A->B"]["ipsae"] == pytest.approx(1 / (1 + 15**2))


def test_atomized_af3_uses_representative_and_excludes_ligand() -> None:
    array = _make_structure(["A"] * 5 + ["B", "Z"])
    array.res_name[:] = ["MSE"] * 5 + ["ALA", "CA"]
    array.atom_name[:] = ["N", "CA", "C", "O", "SE", "CA", "CA"]
    array.element[-1] = "CA"
    groups, nucleic = ipsae.polymer_token_groups(array, ["A"] * 5 + ["B", "Z"], [1] * 7, atomized=True)
    assert groups == {"A": [1], "B": [5]}
    assert not nucleic
    with pytest.raises(ValueError, match="disambiguate"):
        ipsae.polymer_token_groups(array, ["A"] * 4 + ["B", "Z"], [1] * 6, atomized=True)


def test_overlay_ipsae_uses_token_axes_and_excludes_target_self_pair(tmp_path) -> None:
    model = tmp_path / "model.cif"
    structures.save_structure_file(model, _make_structure(["A", "B", "C"]))
    conf = tmp_path / "confidence.npz"
    # PAE axes are C,B,A; A/B have the highest ipSAE, but C is the binder.
    pae = np.array([[0., 2., 4.], [3., 0., 0.], [4., 0., 0.]])
    np.savez(conf, pae=pae, token_chain_ids=np.array(["C", "B", "A"]), residue_index=np.zeros(3, dtype=int))
    artifact = metrics.ModelArtifact("esmfold2_overlay", model, pae_files=[conf], full_confidence=conf)
    scored = metrics.score_model(artifact, {}, None, [], binder_chain="C", rank_by="ipsae")
    assert scored["ipsae_status"] == "ok"
    assert scored["chain_pairs"]["A|B"]["ipsae"] == 1.0
    assert scored["chain_pairs"]["B|C"]["directions"]["C->B"]["ipsae"] == 0.2
    assert scored["rank_by"] == "ipsae"
    assert scored["ipsae_best_target_binder"] == scored["ranking_score"] == 0.2
    assert np.isnan(scored["chain_pairs"]["B|C"]["ipsae_ref"])  # no 3D contacts

    np.savez(conf, pae=pae, token_chain_ids=np.array(["C", "B", "A"]))
    missing = metrics.score_model(artifact, {}, None, [], binder_chain="C", rank_by="ipsae")
    assert missing["ipsae_status"] == "unavailable"
    assert missing["ipsae_best_target_binder"] is None
    assert missing["ipsae_best_target_binder_by_cutoff"] == {"10": None, "15": None, "20": None}
    assert "ipsae_by_cutoff" not in missing["chain_pairs"]["B|C"]
    assert missing["ranking_score"] == -1.0


def test_af3_uses_full_pae_not_summary_pair_minimum(tmp_path) -> None:
    model = tmp_path / "model.cif"
    structures.save_structure_file(model, _make_structure(["A", "B"]))
    conf, summary = (tmp_path / name for name in ("confidence.json", "summary.json"))
    summary.write_text(json.dumps({"chain_pair_pae_min": [[0., 0.], [0., 0.]]}))
    conf.write_text(json.dumps({"pae": [[0., 14.], [18., 0.]],
                                "token_chain_ids": ["A", "B"], "token_res_ids": [1, 1]}))
    artifact = metrics.ModelArtifact("af3", model, confidence_jsons=[summary, conf], full_confidence=conf)
    scored = metrics.score_model(artifact, {}, None, [], binder_chain="B", rank_by="ipsae")
    assert scored["ipsae_status"] == "ok"
    assert scored["chain_pairs"]["A|B"]["ipsae"] == scored["ranking_score"] == 0.0
    by_cutoff = scored["chain_pairs"]["A|B"]["ipsae_by_cutoff"]
    assert by_cutoff["15"]["directions"]["B->A"]["ipsae"] == 0.0
    assert by_cutoff["20"]["directions"]["B->A"]["ipsae"] == pytest.approx(1 / (1 + 18**2))
    assert scored["ipsae_best_target_binder_by_cutoff"]["15"] == pytest.approx(1 / (1 + 14**2))
    changed = metrics.score_model(artifact, {}, None, [], binder_chain="B", rank_by="ipsae",
                                  ipsae_pae_cutoff=17.5, ipsae_report_cutoffs=(15., 20.))
    assert changed["ipsae_report_cutoffs"] == [15., 17.5, 20.]
    assert changed["ranking_score"] == changed["ipsae_best_target_binder_by_cutoff"]["17.5"] > 0.0


def test_flat_ipsae_ranking_uses_lower_backend_and_rejects_stale_cutoff(tmp_path) -> None:
    campaign = tmp_path / "campaign.yaml"
    campaign.write_text("score:\n  predictors: [af3, esmfold2_overlay]\n  output_layout: flat\n"
                        "  binder_chain: B\n  rank_by: ipsae\n  ipsae_pae_cutoff: 10.0\n")
    for name, pair in [("one", (0.9, 0.1)), ("two", (0.6, 0.6))]:
        relaxed = 0.95 if name == "one" else 0.65  # reverse the order at 15/20 Å
        write_fasta(tmp_path / "sequences" / f"{name}.fasta", [(f">{name} chain=A", "A")])
        for backend, value in zip(("af3", "esmfold2_overlay"), pair):
            raw = tmp_path / "predictions" / name / backend
            raw.mkdir(parents=True)
            model, conf = raw / "model.cif", raw / "conf.json"
            model.write_text("test structure\n")
            conf.write_text("test confidence\n")
            doc = {"sequence_id": name, "backbone_id": "", "designer": "", "method": "", "predictor": backend,
                   "models": [{"structure": str(model), "confidence": str(conf), "ranking_score": value,
                               "model_rank": 0, "ipsae_best_target_binder": value, "rank_by": "ipsae",
                               "ipsae_pae_cutoff": 10.0, "ipsae_report_cutoffs": [10., 15., 20.],
                               "ipsae_best_target_binder_by_cutoff": {"10": value, "15": relaxed, "20": relaxed}}]}
            (raw / "scores.json").write_text(json.dumps(doc))
    assert aggregate.finalize(tmp_path, {}, clean=False)["complete"]
    with (tmp_path / "ranking.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["design_id"] for row in rows] == ["two", "one"]
    assert [float(row["consensus_min_target_binder_ipsae"]) for row in rows] == [0.6, 0.1]
    assert [float(row["consensus_min_target_binder_ipsae_at_15A"]) for row in rows] == [0.65, 0.95]
    with (tmp_path / "designs.csv").open() as handle:
        assert "ipsae_best_target_binder_at_20A" in next(csv.DictReader(handle))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["designs"]["two"]["consensus_min_target_binder_ipsae_by_cutoff"]["20"] == 0.65
    original = campaign.read_text()
    for spec in [original + "  ipsae_report_cutoffs: [10, 15, 25]\n", original.replace("10.0", "8.0")]:
        campaign.write_text(spec)
        result = aggregate.finalize(tmp_path, {})
        assert not result["complete"] and not result["cleaned"]
    assert (tmp_path / "predictions").exists()


@pytest.mark.parametrize("cutoff", [0.0, float("nan"), float("inf"), None, True])
def test_cutoff_validation(cutoff) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        ipsae.validate_cutoff(cutoff)


def test_report_cutoffs_include_primary_and_validate_config() -> None:
    assert ipsae.report_cutoffs(8, [20, 15, 15]) == (8., 15., 20.)
    assert ipsae.report_cutoffs(10, []) == (10.,)
    with pytest.raises(ValueError, match="must be a list"):
        ipsae.report_cutoffs(10, "15, 20")
    with pytest.raises(ValueError, match="positive and finite"):
        ipsae.report_cutoffs(10, [0, 20])
