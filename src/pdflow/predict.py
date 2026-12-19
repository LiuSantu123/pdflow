from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import opendde2, structures
from .config import get, run_command, tool_env
from .naming import parse_header, read_fasta


@dataclass
class Chain:
    id: str
    kind: str = "protein"           # protein | dna | rna | ligand
    sequence: str = ""
    ccd: list[str] = field(default_factory=list)
    smiles: str = ""
    msa: str = ""
    templates: list[dict[str, Any]] = field(default_factory=list)
    covalent_bonds: list[list[dict[str, Any]]] = field(default_factory=list)


@dataclass
class Job:
    name: str
    chains: list[Chain]
    seed: int = 1

    @property
    def proteins(self) -> list[Chain]:
        return [chain for chain in self.chains if chain.kind == "protein"]


def _target_entries(campaign: dict[str, Any]) -> list[dict[str, Any]]:
    targets = get(campaign, "targets", {}) or {}
    entries: list[dict[str, Any]] = []
    for name, spec in targets.items():
        if not isinstance(spec, dict):
            continue
        entries.append({"name": name, **spec})
    return entries


def build_job(
    sequence_path: Path,
    campaign: dict[str, Any],
    campaign_dir: Path,
    template_dir: Path,
) -> Job:
    """Combine designed chains with full-length target chains and ligands."""
    records = read_fasta(sequence_path)
    designed: dict[str, Chain] = {}
    for header, sequence in records:
        metadata = parse_header(header)
        chain_id = metadata.get("chain", "A")
        bonds = []
        for item in metadata.get("cyclic", "").split(";"):
            if not item:
                continue
            parts = item.split(":")
            if len(parts) != 5 or parts[0] != chain_id:
                raise ValueError(f"invalid cyclic bond metadata in FASTA header: {header}")
            _, first_res, first_atom, second_res, second_atom = parts
            bonds.append([
                {"chain_id": chain_id, "res_id": int(first_res), "atom_name": first_atom},
                {"chain_id": chain_id, "res_id": int(second_res), "atom_name": second_atom},
            ])
        designed[chain_id] = Chain(
            id=chain_id, kind="protein", sequence=sequence, covalent_bonds=bonds
        )

    targets = _target_entries(campaign)
    full_chains: dict[str, list[Chain]] = {}
    for target in targets:
        design_chain = str(target.get("design_chain", ""))
        predict_chain = str(target.get("predict_chain", design_chain))
        full_path = target.get("full")
        if not full_path:
            continue
        full_path = (campaign_dir / full_path).resolve()
        if not full_path.is_file():
            raise FileNotFoundError(f"target structure not found: {full_path}")
        full_array = structures.load_structure_file(full_path)
        sequence = structures.chain_sequence(full_array, predict_chain)
        sequence_kind = structures.chain_kind(full_array, predict_chain)
        sequence_file = target.get("sequence_file")
        if sequence_file:
            sequence_path = (campaign_dir / sequence_file).resolve()
            sequence_records = read_fasta(sequence_path)
            if not sequence_records:
                raise ValueError(f"target sequence file has no FASTA records: {sequence_path}")
            sequence = sequence_records[0][1]
        if not sequence:
            chains = structures.chain_ids(full_array)
            if not chains:
                continue
            predict_chain = chains[0]
            sequence = structures.chain_sequence(full_array, predict_chain)
            sequence_kind = structures.chain_kind(full_array, predict_chain)
        kind = str(target.get("kind", sequence_kind))
        msa = target.get("msa")
        msa_path = ""
        if msa and kind == "protein":
            candidate = (campaign_dir / msa).resolve()
            if not candidate.is_file():
                raise FileNotFoundError(f"target MSA not found: {candidate}")
            msa_path = str(candidate)
        templates = []
        for item in target.get("templates", []) or []:
            template = dict(item)
            if "mmcifPath" in template:
                if "mmcif" in template:
                    raise ValueError("AF3 template must specify either mmcif or mmcifPath")
                template["mmcif"] = (campaign_dir / template.pop("mmcifPath")).read_text(
                    encoding="utf-8"
                )
            templates.append(template)
        full_chains.setdefault(design_chain, []).append(
            Chain(
                id=predict_chain,
                kind=kind,
                sequence=sequence,
                msa=msa_path,
                templates=templates,
            )
        )
    chains: list[Chain] = []
    for chain_id, chain in designed.items():
        chains.extend(full_chains.pop(chain_id, [chain]))
    chains.extend(chain for group in full_chains.values() for chain in group)

    for ligand in campaign.get("ligands", []) or []:
        chains.append(
            Chain(
                id=str(ligand.get("id", "L")),
                kind="ligand",
                ccd=[str(item) for item in ligand.get("ccd", [])],
                smiles=str(ligand.get("smiles", "")),
            )
        )

    name = sequence_path.stem
    template_dir.mkdir(parents=True, exist_ok=True)
    return Job(name=name, chains=chains, seed=int(get(campaign, "design.seed", 1) or 1))


# --------------------------------------------------------------------------- #
# Input writers
# --------------------------------------------------------------------------- #

def _af3_unpaired_msa(chain: Chain) -> str:
    if not chain.msa:
        return ""
    msa = Path(chain.msa).read_text(encoding="utf-8")
    lines = (line.strip() for line in msa.splitlines() if line.strip())
    header = next(lines, "")
    query: list[str] = []
    for line in lines:
        if line.startswith(">"):
            break
        query.append(line)
    if not header.startswith(">") or "".join(query) != chain.sequence:
        raise ValueError(f"AF3 A3M query must match chain {chain.id}: {chain.msa}")
    return msa


def write_af3_json(job: Job, path: Path) -> Path:
    sequences: list[dict[str, Any]] = []
    for chain in job.chains:
        if chain.kind == "protein":
            entry: dict[str, Any] = {
                "id": chain.id,
                "sequence": chain.sequence,
                "unpairedMsa": _af3_unpaired_msa(chain),
                "pairedMsa": "",
                "templates": list(chain.templates),
            }
            sequences.append({"protein": entry})
        elif chain.kind == "dna":
            sequences.append({"dna": {"id": chain.id, "sequence": chain.sequence}})
        elif chain.kind == "rna":
            sequences.append({"rna": {"id": chain.id, "sequence": chain.sequence}})
        elif chain.kind == "ligand":
            if chain.smiles:
                sequences.append({"ligand": {"id": chain.id, "smiles": chain.smiles}})
            elif chain.ccd:
                sequences.append({"ligand": {"id": chain.id, "ccdCodes": chain.ccd}})
    payload = {
        "name": job.name,
        "modelSeeds": [job.seed],
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 1,
    }
    bonds = [bond for chain in job.chains for bond in chain.covalent_bonds]
    if bonds:
        payload["bondedAtomPairs"] = bonds
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_boltz_yaml(job: Job, path: Path, msa_root: Path | None = None) -> Path:
    sequences: list[dict[str, Any]] = []
    for chain in job.chains:
        if chain.kind == "protein":
            entry: dict[str, Any] = {"id": chain.id, "sequence": chain.sequence}
            if chain.msa:
                entry["msa"] = chain.msa
            elif msa_root is not None:
                # Boltz requires an MSA entry even when no homologues are used.
                msa_root.mkdir(parents=True, exist_ok=True)
                query_msa = msa_root / f"{chain.id}.a3m"
                if not query_msa.is_file():
                    query_msa.write_text(
                        f">query\n{chain.sequence}\n", encoding="utf-8"
                    )
                entry["msa"] = str(query_msa)
            sequences.append({"protein": entry})
        elif chain.kind == "dna":
            sequences.append({"dna": {"id": chain.id, "sequence": chain.sequence}})
        elif chain.kind == "rna":
            sequences.append({"rna": {"id": chain.id, "sequence": chain.sequence}})
        elif chain.kind == "ligand":
            if chain.ccd:
                sequences.append({"ligand": {"id": chain.id, "ccd": chain.ccd[0]}})
            elif chain.smiles:
                sequences.append({"ligand": {"id": chain.id, "smiles": chain.smiles}})
    payload = {"version": 1, "sequences": sequences}
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def write_af3like_json(
    job: Job,
    path: Path,
    msa_root: Path | None,
    query_msa_fallback: bool = False,
) -> Path:
    """Protenix / OpenDDE / Mol-1 share the proteinChain JSON dialect."""
    sequences: list[dict[str, Any]] = []
    for chain in job.chains:
        if chain.kind == "protein":
            entry: dict[str, Any] = {"sequence": chain.sequence, "count": 1}
            if msa_root is not None:
                chain_dir = msa_root / chain.id
                chain_dir.mkdir(parents=True, exist_ok=True)
                target = chain_dir / "non_pairing.a3m"
                if chain.msa:
                    if Path(chain.msa).resolve() != target.resolve():
                        shutil.copyfile(chain.msa, target)
                elif query_msa_fallback and not target.is_file():
                    target.write_text(f">query\n{chain.sequence}\n", encoding="utf-8")
                if target.is_file():
                    entry["msa"] = {"precomputed_msa_dir": str(chain_dir)}
            sequences.append({"proteinChain": entry})
        elif chain.kind == "dna":
            sequences.append({"dnaSequence": {"sequence": chain.sequence, "count": 1}})
        elif chain.kind == "rna":
            sequences.append({"rnaSequence": {"sequence": chain.sequence, "count": 1}})
        elif chain.kind == "ligand":
            if chain.smiles:
                sequences.append({"ligand": {"ligand": chain.smiles, "count": 1}})
            elif chain.ccd:
                sequences.append(
                    {"ligand": {"ligand": f"CCD_{chain.ccd[0]}", "count": 1}}
                )
    payload = [
        {
            "name": job.name,
            "sequences": sequences,
            "modelSeeds": [job.seed],
        }
    ]
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Runner adapters
# --------------------------------------------------------------------------- #

def _common_env(
    predictor_cfg: dict[str, Any], pythonpath: str | None = None
) -> dict[str, str]:
    return tool_env(
        {},
        extra=get(predictor_cfg, "env", {}) or {},
        clean_ld=bool(predictor_cfg.get("clean_ld_library_path", False)),
        pythonpath=pythonpath,
        path_prepend=get(predictor_cfg, "path_prepend"),
    )


def _af3_command(
    predictor: dict[str, Any], input_flag: str, inputs: Path, output: Path
) -> list[str]:
    command = [
        str(predictor["python"]),
        str(predictor["script"]),
        input_flag, str(inputs),
        "--output_dir", str(output),
        "--model_dir", str(predictor["model_dir"]),
        "--run_data_pipeline=false",
        "--num_diffusion_samples", str(int(predictor.get("num_samples", 5))),
    ]
    if predictor.get("db_dir"):
        command += ["--db_dir", str(predictor["db_dir"])]
    command += [str(item) for item in predictor.get("extra_args", [])]
    return command


def run_af3(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    predictor = get(cfg, "predictors.af3", {}) or {}
    input_path = write_af3_json(job, outdir / "input.json")
    command = _af3_command(predictor, "--json_path", input_path, outdir / "output")
    result = run_command(
        command,
        env=_common_env(predictor),
        log_path=outdir / "run.log",
    )
    return {"returncode": result.returncode, "command": command}


def _run_af3_batch(
    jobs: list[Job], outdir: Path, predictor: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch-", dir=outdir))
    inputs, output, log = batch / "inputs", batch / "output", batch / "run.log"
    inputs.mkdir()
    results: dict[str, dict[str, Any]] = {}
    names: dict[str, str] = {}
    for job in jobs:
        # Match AF3's sanitised_name() when resolving the job's output directory.
        name = re.sub(r"[^A-Za-z0-9_.-]", "", job.name.replace(" ", "_"))
        if name in {"", ".", ".."} or name in names:
            raise ValueError(f"invalid or duplicate AF3 output name: {job.name!r}")
        names[name] = job.name
        write_af3_json(job, inputs / f"{name}.json")
    command = _af3_command(predictor, "--input_dir", inputs, output)
    completed = run_command(command, env=_common_env(predictor), log_path=log)
    for name, job_name in names.items():
        directory = output / name
        produced = all(
            (directory / f"{name}_{suffix}").is_file()
            for suffix in ("model.cif", "confidences.json", "summary_confidences.json")
        )
        payload: dict[str, Any] = {
            "returncode": 0 if produced else completed.returncode or -1,
            "batch_returncode": completed.returncode,
            "output": str(directory),
            "log": str(log),
        }
        if not produced:
            payload["error"] = f"Missing completed AF3 output; see {log}"
        results[job_name] = payload
    return results


def run_boltz2(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    predictor = get(cfg, "predictors.boltz2", {}) or {}
    input_path = write_boltz_yaml(job, outdir / "input.yaml", outdir / "msa")
    samples = int(predictor.get("num_samples", 5))
    launcher = predictor.get("launcher")
    if launcher:
        command = [str(item) for item in launcher]
        command += [
            "--input", str(input_path),
            "--out_dir", str(outdir / "output"),
            "--seed", str(job.seed),
            "--diffusion_samples", str(samples),
            "--output_format", "mmcif",
            "--write_full_pae",
        ]
    else:
        command = [
            str(predictor["binary"]),
            "predict", str(input_path),
            "--out_dir", str(outdir / "output"),
            "--cache", str(predictor.get("cache", "")),
            "--diffusion_samples", str(samples),
            "--output_format", "mmcif",
            "--write_full_pae",
            "--seed", str(job.seed),
        ]
    command += [str(item) for item in predictor.get("extra_args", [])]
    result = run_command(
        command,
        env=_common_env(predictor),
        log_path=outdir / "run.log",
    )
    return {"returncode": result.returncode, "command": command}


def _run_af3like(
    job: Job,
    outdir: Path,
    predictor: dict[str, Any],
    binary_key: str = "binary",
    model_flag: str = "--model_name",
) -> dict[str, Any]:
    msa_root = outdir / "msa"
    input_path = write_af3like_json(
        job,
        outdir / "input.json",
        msa_root,
        query_msa_fallback=bool(predictor.get("query_msa_fallback", False)),
    )
    launcher = predictor.get("launcher")
    if launcher:
        command = [str(item) for item in launcher]
    else:
        command = [str(predictor[binary_key]), "pred"]
    command += [
        "-i", str(input_path),
        "-o", str(outdir / "output"),
        "-s", str(job.seed),
        "-e", str(int(predictor.get("num_samples", 5))),
        model_flag, str(predictor.get("model_name", "")),
        "--use_msa", "True",
    ]
    command += [str(item) for item in predictor.get("extra_args", [])]
    result = run_command(
        command,
        env=_common_env(predictor),
        log_path=outdir / "run.log",
    )
    return {"returncode": result.returncode, "command": command}


def run_protenix(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    return _run_af3like(job, outdir, get(cfg, "predictors.protenix2", {}) or {})


def run_opendde(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    return _run_af3like(job, outdir, get(cfg, "predictors.opendde", {}) or {})


def _run_opendde2_batch(
    jobs: list[Job], outdir: Path, predictor: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch-", dir=outdir))
    inputs, output, log = batch / "inputs", batch / "output", batch / "run.log"
    inputs.mkdir()
    use_msa = predictor.get("use_msa", True)
    msa = batch / "msa" if use_msa else None
    if msa is not None:
        msa.mkdir()
    count = int(predictor.get("num_samples", 5))
    if count < 1:
        raise ValueError("OpenDDE 2 num_samples must be positive")
    limit = predictor.get("max_msa_sequences")
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("OpenDDE 2 max_msa_sequences must be a positive integer")
    extra_args = list(map(str, predictor.get("extra_args", [])))
    if any(re.match(r"^--seeds(?:=|$)|^-s(?!-)", option) for option in extra_args):
        raise ValueError("OpenDDE 2 uses each job's modelSeeds; do not pass --seeds in extra_args")
    names = [job.name for job in jobs]
    if len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) for name in names):
        raise ValueError("OpenDDE 2 requires unique, path-safe job names")
    for job in jobs:
        opendde2.write_input(job, inputs / f"{job.name}.json", msa, limit)
    command = [str(predictor["binary"]), "pred", *extra_args,
               "--input", str(inputs), "--out_dir", str(output), "--model_name", "opendde_v2",
               "--use_msa", str(bool(use_msa)).lower(), "--sample", str(count),
               "--need_atom_confidence", "true"]
    completed = run_command(command, env=_common_env(predictor), log_path=log)
    results = {}
    for job in jobs:
        directory = output / job.name / f"seed_{job.seed}" / "predictions"
        produced = all(path.is_file() and path.stat().st_size for rank in range(count)
                       for path in opendde2.sample_files(directory, job.name, rank))
        results[job.name] = {
            "returncode": 0 if produced else completed.returncode or -1,
            "batch_returncode": completed.returncode,
            "output": str(directory), "log": str(log),
            "model_name": "opendde_v2", "num_samples": count,
            **({} if produced else {"error": f"Incomplete OpenDDE 2 sample set; see {log}"}),
        }
    return results


def run_opendde2(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    return _run_opendde2_batch([job], outdir, get(cfg, "predictors.opendde2", {}) or {})[job.name]


def run_mol1(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    return _run_af3like(job, outdir, get(cfg, "predictors.mol1", {}) or {})


def run_esmfold(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    predictor = get(cfg, "predictors.esmfold2", {}) or {}
    proteins = job.proteins
    if len(job.chains) != 1 or len(proteins) != 1:
        return {
            "returncode": 0,
            "skipped": "ESMFold only folds single-chain proteins; "
                       "use AF3/Boltz2/Protenix for complexes.",
        }
    fasta = outdir / "input.fasta"
    fasta.write_text(f">{job.name}\n{proteins[0].sequence}\n", encoding="utf-8")
    command = [
        str(predictor["python"]),
        str(predictor["script"]),
        "-i", str(fasta),
        "-o", str(outdir / "output"),
        "--weights", str(predictor.get("weights", "")),
    ]
    command += [str(item) for item in predictor.get("extra_args", [])]
    env = tool_env(
        {},
        extra=get(predictor, "env", {}) or {},
        clean_ld=bool(predictor.get("clean_ld_library_path", False)),
        pythonpath=get(predictor, "pythonpath"),
    )
    result = run_command(command, env=env, log_path=outdir / "run.log")
    return {"returncode": result.returncode, "command": command}


def esmfold2_overlay_env(predictor: dict[str, Any]) -> dict[str, str]:
    env = _common_env(predictor, pythonpath=predictor.get("pythonpath"))
    if predictor.get("python"):
        env["ESMFOLD2_PYTHON"] = str(predictor["python"])
    return env


def _write_esmfold2_input(job: Job, directory: Path) -> None:
    if job.name in {"", ".", ".."} or Path(job.name).name != job.name:
        raise ValueError("ESMFold2 job name must be a file stem")
    if not job.chains or any(chain.kind != "protein" for chain in job.chains):
        raise ValueError("ESMFold2 overlay accepts protein-only inputs")
    if len(set(chain.id for chain in job.chains)) != len(job.chains):
        raise ValueError("ESMFold2 requires unique chain IDs")
    by_protein: dict[tuple[str, Path | None], dict[str, Any]] = {}
    for chain in job.chains:
        if not re.fullmatch(r"[A-Z]+", chain.id):
            raise ValueError("ESMFold2 requires an uppercase alphabetic chain ID")
        if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYX]+", chain.sequence):
            raise ValueError("ESMFold2 requires an ungapped amino acid sequence")
        source = Path(chain.msa).resolve() if chain.msa else None
        key = (chain.sequence, source)
        if key not in by_protein:
            record: dict[str, Any] = {"sequence": chain.sequence, "chains": []}
            if source is not None:
                a3m = source.read_bytes()
                lines = (line.strip() for line in a3m.splitlines() if line.strip())
                header = next(lines, b"")
                query: list[bytes] = []
                for line in lines:
                    if line.startswith(b">"):
                        break
                    query.append(line)
                else:
                    line = b""
                if not header.startswith(b">") or b"".join(query) != chain.sequence.encode("ascii"):
                    raise ValueError(f"ESMFold2 A3M query must match chain {chain.id}")
                if line.startswith(b">"):
                    msa_name = f"msa-{hashlib.sha256(a3m).hexdigest()}.a3m"
                    if not (directory / msa_name).exists():
                        (directory / msa_name).write_bytes(a3m)
                    record["msa"] = msa_name
            by_protein[key] = record
        by_protein[key]["chains"].append(chain.id)
    (directory / f"{job.name}.json").write_text(
        json.dumps({"proteins": list(by_protein.values())}), encoding="utf-8"
    )


def _run_esmfold2_batch(
    jobs: list[Job], outdir: Path, predictor: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    eligible: list[Job] = []
    for job in jobs:
        if not predictor.get("enabled", False):
            results[job.name] = {"returncode": 0, "skipped": "esmfold2_overlay is disabled"}
        elif not job.chains or any(chain.kind != "protein" for chain in job.chains):
            results[job.name] = {
                "returncode": 0,
                "skipped": "ESMFold2 overlay accepts protein-only inputs",
            }
        else:
            eligible.append(job)
    if not eligible:
        return results

    repo = Path(str(predictor.get("repo", ""))).expanduser()
    script = (repo / "scripts" / "esmfold2_50.sh").resolve()
    env = esmfold2_overlay_env(predictor)
    missing = [
        key for key in ("ESMFOLD2_WEIGHTS", "ESMFOLD2_ESMC")
        if not env.get(key) or not Path(env[key]).is_dir()
    ]
    if not script.is_file() or missing:
        error = (f"ESMFold2 overlay script not found: {script}" if not script.is_file()
                 else "Configure local checkpoint directories: " + ", ".join(missing))
        results.update({job.name: {"returncode": -1, "error": error} for job in eligible})
        return results

    outdir = outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    batch_dir = Path(tempfile.mkdtemp(prefix="batch-", dir=outdir))
    output = batch_dir / "output"
    log = batch_dir / "run.log"
    with tempfile.TemporaryDirectory(prefix="inputs-", dir=batch_dir) as temporary:
        input_dir = Path(temporary)
        submitted: list[Job] = []
        for job in eligible:
            try:
                _write_esmfold2_input(job, input_dir)
            except (OSError, ValueError) as exc:
                results[job.name] = {"returncode": -1, "error": str(exc)}
            else:
                submitted.append(job)
        if not submitted:
            return results
        if len({job.seed for job in submitted}) != 1:
            raise ValueError("ESMFold2 requires one shared seed per batch")
        command = [
            "bash", str(script), str(input_dir), str(output),
            "--mode", str(predictor.get("mode", "blackwell")),
            "--seed", str(submitted[0].seed),
            *map(str, predictor.get("extra_args", [])),
        ]
        completed = run_command(command, env=env, log_path=log)

    summary_path = output / "summary.json"
    rows: dict[str, dict] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = {row["design"]: row for row in summary.get("results", [])}
    for job in submitted:
        row = rows.get(job.name, {})
        structure = output / "structures" / f"{job.name}_model.cif"
        confidence = output / "confidences" / f"{job.name}_confidences.npz"
        payload: dict[str, Any] = {"output": str(output), "log": str(log), "templates_used": False}
        if row.get("status") == "ok" and structure.is_file() and confidence.is_file():
            payload["returncode"] = 0
        else:
            payload["returncode"] = completed.returncode or -1
            payload["error"] = row.get("error") or f"Missing completed ESMFold2 output; see {log}"
        results[job.name] = payload
    return results


def run_esmfold2_overlay(job: Job, outdir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    predictor = get(cfg, "predictors.esmfold2_overlay", {}) or {}
    return _run_esmfold2_batch([job], outdir, predictor)[job.name]


RUNNERS = {
    "af3": run_af3,
    "boltz2": run_boltz2,
    "protenix2": run_protenix,
    "opendde": run_opendde,
    "opendde2": run_opendde2,
    "mol1": run_mol1,
    "esmfold2": run_esmfold,
    "esmfold2_overlay": run_esmfold2_overlay,
}


def run_jobs(
    cfg: dict[str, Any],
    jobs: list[Job],
    predictors: list[str],
    outroot: Path,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    unknown = [name for name in predictors if name not in RUNNERS]
    if unknown:
        raise ValueError(f"unknown predictors: {unknown}")
    overlay_results: dict[str, dict[str, Any]] = {}
    if "esmfold2_overlay" in predictors:
        try:
            overlay_results = _run_esmfold2_batch(
                jobs, outroot / "_batches" / "esmfold2_overlay",
                get(cfg, "predictors.esmfold2_overlay", {}) or {},
            )
        except (OSError, ValueError, KeyError) as exc:
            overlay_results = {
                job.name: {"returncode": -1, "error": str(exc)} for job in jobs
            }
    af3_results: dict[str, dict[str, Any]] = {}
    if "af3" in predictors and jobs:
        try:
            af3_results = _run_af3_batch(
                jobs, outroot / "_af3_batches", get(cfg, "predictors.af3", {}) or {}
            )
        except (OSError, ValueError, KeyError) as exc:
            af3_results = {job.name: {"returncode": -1, "error": str(exc)} for job in jobs}
    opendde2_results: dict[str, dict[str, Any]] = {}
    if "opendde2" in predictors and jobs:
        try:
            opendde2_results = _run_opendde2_batch(
                jobs, outroot / "_batches" / "opendde2", get(cfg, "predictors.opendde2", {}) or {}
            )
        except (OSError, ValueError, KeyError) as exc:
            opendde2_results = {job.name: {"returncode": -1, "error": str(exc)} for job in jobs}
    batches = {"af3": af3_results, "esmfold2_overlay": overlay_results, "opendde2": opendde2_results}
    for job in jobs:
        for predictor_name in predictors:
            outdir = outroot / job.name / predictor_name
            outdir.mkdir(parents=True, exist_ok=True)
            if predictor_name in batches:
                payload = batches[predictor_name][job.name]
                payload.update(job=job.name, predictor=predictor_name, outdir=str(outdir))
                (outdir / "status.json").write_text(json.dumps(payload, indent=2))
                results.append(payload)
                continue
            try:
                payload = RUNNERS[predictor_name](job, outdir, cfg)
            except Exception as exc:  # keep the campaign running
                payload = {"returncode": -1, "error": str(exc)}
            payload.update(
                {"job": job.name, "predictor": predictor_name, "outdir": str(outdir)}
            )
            produced = any(
                path.suffix.lower() in {".cif", ".pdb"}
                for path in outdir.rglob("*")
                if path.is_file()
            )
            accepted = set(
                get(cfg, f"predictors.{predictor_name}.accept_returncodes", [0])
            )
            if produced and payload.get("returncode") in accepted:
                if payload.get("returncode") != 0:
                    payload["original_returncode"] = payload["returncode"]
                    payload["partial"] = True
                    payload["returncode"] = 0
            elif (
                payload.get("returncode") == 0
                and not produced
                and not payload.get("skipped")
            ):
                payload["returncode"] = -1
                payload["error"] = "predictor exited successfully but produced no structures"
            (outdir / "status.json").write_text(json.dumps(payload, indent=2))
            results.append(payload)
    return results
