from __future__ import annotations

import filecmp
import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from . import campaign, ipsae, metrics, structures, tmol_score
from .config import get
from .naming import parse_header, read_fasta, slug


def _sequence_records(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    chains: dict[str, str] = {}
    metadata: dict[str, str] = {}
    for header, sequence in read_fasta(path):
        parsed = parse_header(header)
        metadata.update({key: value for key, value in parsed.items() if key != "id"})
        chain = parsed.get("chain", "A")
        chains[chain] = sequence
    return chains, metadata


def _align_pairs(spec: dict[str, Any]) -> list[tuple[str, str]]:
    align_chains = get(spec, "score.align_chains", None)
    targets = get(spec, "targets", {}) or {}
    mapping: dict[str, str] = {}
    for target in targets.values():
        design_chain = str(target.get("design_chain", ""))
        predict_chain = str(target.get("predict_chain", design_chain))
        if design_chain:
            mapping[design_chain] = predict_chain
    chains = align_chains if align_chains else ["A"]
    # US-align takes (mobile=prediction, target=design backbone).
    return [(mapping.get(str(chain), str(chain)), str(chain)) for chain in chains]


def _ipsae_cutoffs(spec: dict[str, Any]) -> tuple[float, tuple[float, ...]]:
    primary = ipsae.validate_cutoff(get(spec, "score.ipsae_pae_cutoff", ipsae.DEFAULT_PAE_CUTOFF))
    return primary, ipsae.report_cutoffs(primary, get(spec, "score.ipsae_report_cutoffs", ipsae.DEFAULT_REPORT_CUTOFFS))


def score_campaign(root: Path, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(root)
    spec = campaign.load_spec(root)
    layout = campaign.paths(root)
    predictor_names = list(get(spec, "score.predictors", []) or [])
    align_pairs = _align_pairs(spec)
    motif = get(spec, "score.motif", None) or None
    binder_chain = get(spec, "score.binder_chain", None) or None
    rank_by = get(spec, "score.rank_by", "composite")
    if rank_by not in ("composite", "ipsae") or (rank_by == "ipsae" and not isinstance(binder_chain, str)):
        raise ValueError("score.rank_by must be composite, or ipsae with score.binder_chain")
    pae_cutoff, report_cutoffs = _ipsae_cutoffs(spec)
    target_chains = frozenset(
        str(chain) for target in (spec.get("targets") or {}).values() if isinstance(target, dict)
        if (chain := target.get("predict_chain") or target.get("design_chain"))
    )
    use_tmol = bool(get(spec, "score.tmol", True))
    manifest = {record["backbone_id"]: record for record in campaign.read_manifest(root)}

    summary: list[dict[str, Any]] = []
    overlay_summaries: dict[Path, dict[str, dict[str, Any]]] = {}
    for sequence_path in sorted(layout["sequences"].glob("*.fasta")):
        if sequence_path.name == "all.fasta":
            continue
        seq_id = sequence_path.stem
        chains, metadata = _sequence_records(sequence_path)
        backbone_name = metadata.get("backbone", "")
        record = manifest.get(backbone_name, {})
        backbone_rel = record.get("path", "")
        backbone = root / backbone_rel if backbone_rel else None
        if backbone is not None and not backbone.is_file():
            backbone = None

        for predictor_name in predictor_names:
            predictor_dir = layout["predictions"] / seq_id / predictor_name
            search_root = predictor_dir / "output"
            if not search_root.is_dir():
                search_root = predictor_dir
            status_path = predictor_dir / "status.json"
            status = (
                json.loads(status_path.read_text(encoding="utf-8"))
                if status_path.is_file() else {}
            )
            if predictor_name == "esmfold2_overlay":
                artifacts = []
                if not status.get("skipped") and status.get("returncode", 0) == 0:
                    if status.get("output"):
                        search_root = Path(status["output"])
                    if search_root not in overlay_summaries:
                        path = search_root / "summary.json"
                        document = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                        overlay_summaries[search_root] = {
                            row["design"]: row for row in document.get("results", [])
                        }
                    artifacts = metrics.discover_models(
                        predictor_name, search_root, design=seq_id,
                        batch_summary=overlay_summaries[search_root],
                    )
            elif predictor_name in {"af3", "opendde2"} and status:
                artifacts = []
                if status.get("returncode") == 0:
                    artifacts = metrics.discover_models(
                        predictor_name, Path(status.get("output") or search_root)
                    )
                    if predictor_name == "opendde2" and len(artifacts) != status.get("num_samples"):
                        status["error"] = "OpenDDE 2 output no longer has every expected sample"
                        artifacts = []
            else:
                artifacts = metrics.discover_models(predictor_name, search_root)
            if not artifacts:
                predictor_dir.mkdir(parents=True, exist_ok=True)
                payload = {
                    "sequence_id": seq_id,
                    "backbone_id": backbone_name,
                    "backbone_path": str(backbone) if backbone else "",
                    "designer": metadata.get("designer", ""),
                    "method": metadata.get("method", ""),
                    "chains": chains,
                    "predictor": predictor_name,
                    "best_model_rank": None,
                    "best_ranking_score": -1.0,
                    "models": [],
                    "error": status.get("error")
                    or status.get("skipped")
                    or "no prediction structures found",
                }
                (predictor_dir / "scores.json").write_text(
                    json.dumps(payload, indent=2, default=float), encoding="utf-8"
                )
                summary.append(payload)
                continue
            scored: list[dict[str, Any]] = []
            for artifact in artifacts:
                scored.append(
                    metrics.score_model(
                        artifact,
                        cfg,
                        backbone,
                        align_pairs,
                        motif=motif,
                        binder_chain=binder_chain,
                        ipsae_pae_cutoff=pae_cutoff,
                        ipsae_report_cutoffs=report_cutoffs,
                        rank_by=rank_by,
                        target_chains=target_chains,
                    )
                )
            best = max(scored, key=_sample_rank_key)
            if use_tmol and not best.get("error"):
                tmol_dir = predictor_dir / "tmol"
                tmol_metrics = tmol_score.run_tmol(
                    cfg,
                    [Path(best["structure"])],
                    tmol_dir,
                    log_path=tmol_dir / "tmol.log",
                )
                best["tmol"] = tmol_metrics.get(str(Path(best["structure"]).resolve()), {})
            payload = {
                "sequence_id": seq_id,
                "backbone_id": backbone_name,
                "backbone_path": str(backbone) if backbone else "",
                "designer": metadata.get("designer", ""),
                "method": metadata.get("method", ""),
                "chains": chains,
                "predictor": predictor_name,
                "best_model_rank": best.get("model_rank", 0),
                "best_ranking_score": best.get("ranking_score", 0.0),
                "models": scored,
            }
            (predictor_dir / "scores.json").write_text(
                json.dumps(payload, indent=2, default=float), encoding="utf-8"
            )
            summary.append(payload)
    return summary


def _model_rank_key(model: dict[str, Any]) -> tuple[float, float]:
    return model.get("ranking_score", 0.0), model.get("composite_score", 0.0)


def _sample_rank_key(model: dict[str, Any]) -> tuple[float, float]:
    if model.get("predictor") == "opendde2":
        return -float(model["model_rank"]), 0.0
    return _model_rank_key(model)


def _flatten_model(row: dict[str, Any], model: dict[str, Any]) -> dict[str, Any]:
    pair_margins = {
        key: value.get("iptm", float("nan"))
        for key, value in (model.get("chain_pairs") or {}).items()
    }
    interface = {
        key: {
            "ipae": value.get("ipae"),
            "ipsae": value.get("ipsae"),
            "ipsae_ref": value.get("ipsae_ref"),
            "delta_sasa": value.get("delta_sasa"),
            "sc_approx": value.get("sc_approx"),
            "n_interface_residues_a": value.get("n_interface_residues_a"),
            "n_interface_residues_b": value.get("n_interface_residues_b"),
        }
        for key, value in (model.get("chain_pairs") or {}).items()
    }
    pair_ipsae = {
        key: {k: value[k] for k in ("ipsae", "ipsae_d0chn", "ipsae_d0dom", "directions", "ipsae_by_cutoff")
              if k in value}
        for key, value in (model.get("chain_pairs") or {}).items() if "ipsae" in value
    }
    binder_ipsae = model.get("ipsae_best_target_binder_by_cutoff", {})
    tmol = model.get("tmol") or {}
    return {
        "design_id": row["sequence_id"],
        "backbone_id": row["backbone_id"],
        "designer": row["designer"],
        "sequence_method": row["method"],
        "predictor": row["predictor"],
        "model_rank": model.get("model_rank"),
        "structure": model.get("structure"),
        "ptm": model.get("ptm"),
        "iptm": model.get("iptm"),
        "iptm_best_target_binder": model.get("iptm_best_target_binder"),
        "ipsae_best_target_binder": model.get("ipsae_best_target_binder"),
        **{f"ipsae_best_target_binder_at_{cutoff}A": value for cutoff, value in binder_ipsae.items()},
        "ipsae_pae_cutoff": model.get("ipsae_pae_cutoff"),
        "ipsae_status": model.get("ipsae_status"),
        "ipsae_error": model.get("ipsae_error"),
        "rank_by": model.get("rank_by"),
        "mean_pae": model.get("mean_pae"),
        "mean_plddt": model.get("mean_plddt"),
        "ranking_score": model.get("ranking_score"),
        "usalign_global_rmsd": (model.get("usalign", {}).get("global", {}) or {}).get("rmsd"),
        "usalign_global_tm": (model.get("usalign", {}).get("global", {}) or {}).get("tm_score"),
        "per_chain_json": json.dumps(model.get("per_chain", {}), default=float),
        "chain_pair_iptm_json": json.dumps(pair_margins, default=float),
        "chain_pair_ipsae_json": json.dumps(pair_ipsae, allow_nan=False),
        "interface_json": json.dumps(interface, default=float),
        "usalign_per_chain_json": json.dumps(
            model.get("usalign", {}).get("per_chain", {}), default=float
        ),
        "motif_rmsd_json": json.dumps(
            model.get("usalign", {}).get("motif", {}), default=float
        ),
        "physchem_json": json.dumps(model.get("physchem", {}), default=float),
        "tmol_total_score": tmol.get("total_score"),
        "tmol_json": json.dumps(tmol, default=float),
        "error": model.get("error", ""),
        "all_models_json": json.dumps(row.get("models", []), default=float),
        "backbone_path": row.get("backbone_path", ""),
        "sequence_json": json.dumps(row.get("chains", {})),
    }


def _json_finite(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_finite(item) for item in value]
    return value


def _has_current_scores(model: dict[str, Any], rank_by: str, primary: float, cutoffs: tuple[float, ...]) -> bool:
    return (model.get("rank_by") == rank_by
            and model.get("ipsae_pae_cutoff") == primary
            and model.get("ipsae_report_cutoffs") == list(cutoffs)
            and set(model.get("ipsae_best_target_binder_by_cutoff", {})) == {ipsae.cutoff_key(c) for c in cutoffs})


def _finalize_flat(root: Path, spec: dict[str, Any], clean: bool) -> dict[str, Any]:
    """Retain one winning prediction per design and all backends' metrics."""
    layout = campaign.paths(root)
    names = get(spec, "score.predictors", []) or []
    rank_by = get(spec, "score.rank_by", "composite")
    primary, cutoffs = _ipsae_cutoffs(spec)
    cutoff_keys = [ipsae.cutoff_key(c) for c in cutoffs]
    if not names or not set(names) <= {"af3", "esmfold2_overlay", "opendde2"}:
        raise ValueError("flat output supports AF3, ESMFold2 overlay, and OpenDDE 2")
    if clean and (root / "_archive" / "predictions").exists():
        raise ValueError("resolve the existing _archive/predictions before cleanup")

    designs: dict[str, Any] = {}
    index: dict[str, Any] = {}
    copied: list[tuple[Path, Path]] = []
    rows: list[dict[str, Any]] = []
    ranking: list[dict[str, Any]] = []
    winners: dict[str, tuple[str, dict, dict]] = {}
    jobs = sorted(p.stem for p in layout["sequences"].glob("*.fasta") if p.stem != "all")
    complete = bool(jobs)
    for name in jobs:
        design: dict[str, Any] = {"predictions": {}}
        candidates: list[tuple[str, dict, dict]] = []
        for backend in names:
            folder = layout["predictions"] / name / backend
            scores = folder / "scores.json"
            payload = json.loads(scores.read_text()) if scores.is_file() else {}
            models = payload.get("models", [])
            eligible = [model for model in models if not model.get("error") and model.get("confidence")
                        and Path(model["confidence"]).is_file() and Path(model["structure"]).is_file()
                        and _has_current_scores(model, rank_by, primary, cutoffs)
                        and (rank_by != "ipsae" or model.get("ipsae_best_target_binder") is not None)]
            if eligible and (backend != "opendde2" or len(eligible) == len(models)):
                best = max(eligible, key=_sample_rank_key)
                row = _flatten_model(payload, best)
                candidates.append((backend, best, row))
                rows.append(row)
            else:
                best = None
                complete = False
                error = payload.get("error") or next((m["error"] for m in models if m.get("error")), "")
                fallback = "no model scored with current settings and full confidence; run pdflow score"
                rows.append({"design_id": name, "predictor": backend, "error": error or fallback})
            design["predictions"][backend] = {
                "best_model_rank": best["model_rank"] if best else None,
                "models": [{key: value for key, value in model.items() if key not in {"structure", "confidence"}}
                           for model in models],
                "error": rows[-1].get("error", ""),
            }
            status = folder / "status.json"
            if status.is_file():
                record = json.loads(status.read_text())
                log = record.get("log")
                if log and Path(log).is_file():
                    layout["log"].mkdir(exist_ok=True)
                    log_copy = layout["log"] / f"{backend}-{Path(log).parent.name}.log"
                    if not log_copy.exists():
                        shutil.copyfile(log, log_copy)
                if backend == "af3" and record.get("output"):
                    terms = Path(record["output"]) / "TERMS_OF_USE.md"
                    if terms.is_file() and not (root / "AF3_OUTPUT_TERMS_OF_USE.md").exists():
                        shutil.copyfile(terms, root / "AF3_OUTPUT_TERMS_OF_USE.md")
        winner = max(candidates, key=lambda item: _model_rank_key(item[1]), default=None)
        binder_scores = [item[1].get("iptm_best_target_binder") for item in candidates]
        consensus = min(binder_scores) if len(binder_scores) == len(names) and None not in binder_scores else None
        consensus_ipsae = {}
        for key in cutoff_keys:
            values = [model["ipsae_best_target_binder_by_cutoff"][key] for _, model, _ in candidates]
            consensus_ipsae[key] = min(values) if len(values) == len(names) and None not in values else None
        rank = {"design_id": name, "models_completed": len(candidates), "consensus_min_target_binder_iptm": consensus,
                "consensus_min_target_binder_ipsae": consensus_ipsae[ipsae.cutoff_key(primary)],
                "best_predictor": winner[0] if winner else None, "best_ranking_score": winner[1]["ranking_score"] if winner else None}
        if winner:
            winners[name] = winner
        design.update(rank, best=None, consensus_min_target_binder_ipsae_by_cutoff=consensus_ipsae)
        designs[name] = design
        ranking.append({**rank, **{f"consensus_min_target_binder_ipsae_at_{key}A": value
                                   for key, value in consensus_ipsae.items()}})

    if complete:
        for name, (backend, model, row) in winners.items():
            retained: dict[str, str] = {"predictor": backend}
            for key, directory in (("structure", "structures"), ("confidence", "confidences")):
                source = Path(model[key]).resolve()
                suffix = "model" if key == "structure" else "confidences"
                dest = root / directory / f"{name}_{suffix}{source.suffix}"
                dest.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, dest)
                if not dest.stat().st_size or not filecmp.cmp(source, dest, shallow=False):
                    raise ValueError(f"could not verify retained {key}: {dest}")
                copied.append((source, dest))
                retained[key] = str(dest.relative_to(root))
            index[name] = retained
            row["final_structure"] = retained["structure"]
            designs[name]["best"] = retained

    table = pd.DataFrame(rows).drop(columns=["structure", "all_models_json"], errors="ignore")
    table.to_csv(layout["csv"], index=False)
    consensus_key = "consensus_min_target_binder_ipsae" if rank_by == "ipsae" else "consensus_min_target_binder_iptm"
    ranking.sort(key=lambda r: (r[consensus_key] is not None,
                                r[consensus_key] or 0,
                                r["best_ranking_score"] or 0), reverse=True)
    pd.DataFrame(ranking).to_csv(root / "ranking.csv", index=False)
    for path, data in [(root / "summary.json", {"complete": complete, "rank_by": rank_by,
                                               "ipsae_pae_cutoff": primary, "ipsae_report_cutoffs": list(cutoffs),
                                               "designs": designs}),
                       (root / "index.json", index)]:
        path.write_text(json.dumps(_json_finite(data), indent=2, allow_nan=False) + "\n")
    cleaned = False
    if clean and complete:
        archive = root / "_archive" / "predictions"
        archive.parent.mkdir(exist_ok=True)
        old = layout["predictions"].resolve()
        old.rename(archive)
        try:
            for src, dst in copied:
                if not filecmp.cmp(archive / src.relative_to(old), dst, shallow=False):
                    raise ValueError(f"retained output failed archive verification: {dst}")
        except Exception:
            archive.rename(old)
            raise
        shutil.rmtree(archive)
        if not any(archive.parent.iterdir()):
            archive.parent.rmdir()
        cleaned = True
    return {"designs": len(designs), "rows": len(rows), "csv": str(layout["csv"]),
            "summary": str(root / "summary.json"), "complete": complete, "cleaned": cleaned}


def finalize(root: Path, cfg: dict[str, Any], clean: bool = True) -> dict[str, Any]:
    root = Path(root)
    spec = campaign.load_spec(root)
    if get(spec, "score.output_layout") == "flat" or "opendde2" in (get(spec, "score.predictors", []) or []):
        return _finalize_flat(root, spec, clean)
    rank_by = get(spec, "score.rank_by", "composite")
    primary, cutoffs = _ipsae_cutoffs(spec)
    layout = campaign.paths(root)
    rows: list[dict[str, Any]] = []
    per_design: dict[str, dict[str, Any]] = {}

    for scores_path in sorted(layout["predictions"].glob("*/*/scores.json")):
        payload = json.loads(scores_path.read_text(encoding="utf-8"))
        seq_id = payload["sequence_id"]
        models = payload.get("models", [])
        if any(not m.get("error") and not _has_current_scores(m, rank_by, primary, cutoffs) for m in models):
            raise ValueError(f"stale scoring settings in {scores_path}; run pdflow score before finalize")
        if models:
            best_model = max(models, key=_model_rank_key)
        else:
            best_model = {
                "error": payload.get("error", "no prediction models"),
                "ranking_score": -1.0,
            }
        row = _flatten_model(payload, best_model)
        row["is_best"] = False
        rows.append(row)
        design = per_design.setdefault(
            seq_id,
            {
                "design_id": seq_id,
                "backbone_id": payload["backbone_id"],
                "backbone_path": payload.get("backbone_path", ""),
                "designer": payload.get("designer", ""),
                "sequence_method": payload.get("method", ""),
                "sequences": payload.get("chains", {}),
                "predictions": {},
                "created": datetime.now().isoformat(timespec="seconds"),
                "task": get(spec, "task", ""),
            },
        )
        design["predictions"][payload["predictor"]] = {
            "best_model": best_model,
            "best_model_rank": payload.get("best_model_rank"),
            "best_ranking_score": payload.get("best_ranking_score"),
            "n_models": len(models),
            "models": models,
            "error": payload.get("error", ""),
        }

    if not rows:
        return {"designs": 0, "rows": 0, "csv": ""}

    dataframe = pd.DataFrame(rows)
    for design_id in dataframe["design_id"].unique():
        subset = dataframe[dataframe["design_id"] == design_id]
        best_index = subset["ranking_score"].idxmax()
        error_value = dataframe.loc[best_index, "error"]
        if not isinstance(error_value, str) or not error_value:
            dataframe.loc[best_index, "is_best"] = True

    layout["final"].mkdir(parents=True, exist_ok=True)
    dataframe["final_structure"] = ""
    for design_id, design in per_design.items():
        rows_for_design = dataframe[dataframe["design_id"] == design_id]
        best_row = rows_for_design.loc[rows_for_design["ranking_score"].idxmax()]
        best_predictor = str(best_row["predictor"])
        best_model = design["predictions"][best_predictor]["best_model"]
        design_dir = layout["final"] / slug(design_id)
        design_dir.mkdir(parents=True, exist_ok=True)
        design["intermediates_deleted"] = bool(clean)
        if best_model.get("error"):
            design["best"] = None
            design["error"] = best_model["error"]
            (design_dir / "full_data.json").write_text(
                json.dumps(design, indent=2, default=float), encoding="utf-8"
            )
            continue
        best_path = design_dir / "best.cif"
        array = structures.load_structure_file(best_model["structure"])
        structures.save_structure_file(best_path, array)
        design["best"] = {
            "predictor": best_predictor,
            "model_rank": best_model.get("model_rank"),
            "structure": str(best_path.relative_to(root)),
            "metrics": best_model,
        }
        dataframe.loc[best_row.name, "final_structure"] = str(
            best_path.relative_to(root)
        )
        (design_dir / "full_data.json").write_text(
            json.dumps(design, indent=2, default=float), encoding="utf-8"
        )

    dataframe = dataframe.drop(columns=["all_models_json"], errors="ignore")
    dataframe.to_csv(layout["csv"], index=False)

    archived = {
        "designs": len(per_design),
        "rows": len(dataframe),
        "csv": str(layout["csv"]),
    }
    if clean:
        batch_root = layout["predictions"] / "_batches"
        if batch_root.is_dir():
            # Shared predictor runs contain the retained structures, raw
            # confidence arrays and run summaries, not just intermediates.
            for path in layout["predictions"].iterdir():
                if path != batch_root and path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
        else:
            shutil.rmtree(layout["predictions"], ignore_errors=True)
        shutil.rmtree(layout["design_runs"], ignore_errors=True)
        # RFD4/Hydra writes its run directory next to the campaign.
        shutil.rmtree(layout["root"] / "hydra_outputs", ignore_errors=True)
        for path in layout["backbones"].glob("*.pdb"):
            if path.stem not in {design["backbone_id"] for design in per_design.values()}:
                path.unlink(missing_ok=True)
        archived["cleaned"] = True
    return archived
