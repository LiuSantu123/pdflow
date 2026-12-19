from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .structures import AtomArray

if TYPE_CHECKING:
    from .predict import Job


def _limited_msa(source: Path, msa_dir: Path, limit: int) -> Path:
    digest = hashlib.sha256(str(source).encode()).hexdigest()
    target = msa_dir / f"msa-{digest}-{limit}.a3m"
    if not target.exists():
        count = 0
        lines = []
        with source.open(encoding="utf-8") as handle:
            for line in handle:
                if line.startswith(">"):
                    if count == limit:
                        break
                    count += 1
                lines.append(line)
        if not count or not lines[0].startswith(">"):
            raise ValueError(f"OpenDDE 2 A3M has no leading FASTA record: {source}")
        target.write_text("".join(lines), encoding="utf-8")
    return target


def write_input(job: Job, path: Path, msa_dir: Path | None, max_msa_sequences: int | None = None) -> None:
    entities = []
    entity_ids: dict[str, str] = {}
    if not job.chains or len({chain.id for chain in job.chains}) != len(job.chains):
        raise ValueError(f"{job.name}: OpenDDE requires nonempty, distinct chain IDs")
    for index, chain in enumerate(job.chains):
        entity_ids[chain.id] = str(index + 1)
        entry: dict[str, Any] = {"count": 1, "id": [chain.id]}
        if chain.kind == "ligand":
            ligand = chain.smiles or (f"CCD_{chain.ccd[0]}" if len(chain.ccd) == 1 else "")
            if not ligand:
                raise ValueError(f"{job.name}: each ligand needs a SMILES or one CCD code")
            entities.append({"ligand": {**entry, "ligand": ligand}})
            continue
        kind = {"protein": "proteinChain", "dna": "dnaSequence", "rna": "rnaSequence"}[chain.kind]
        entry["sequence"] = chain.sequence
        if chain.kind == "protein" and msa_dir is not None:
            if chain.msa:
                alignment = Path(chain.msa).resolve(strict=True)
                if not alignment.is_file():
                    raise ValueError(f"OpenDDE 2 A3M is not a file: {alignment}")
                if max_msa_sequences is not None:
                    alignment = _limited_msa(alignment, msa_dir, max_msa_sequences)
            else:
                alignment = msa_dir / f"{job.name}-{index}.a3m"
                alignment.write_text(f">query\n{chain.sequence}\n", encoding="utf-8")
            entry["unpairedMsaPath"] = str(alignment)
        entities.append({kind: entry})
    record: dict[str, Any] = {"name": job.name, "modelSeeds": [job.seed], "sequences": entities}
    bonds = []
    for chain in job.chains:
        for bond in chain.covalent_bonds:
            if len(bond) != 2:
                raise ValueError(f"{job.name}: covalent bonds must have two atom endpoints")
            first, second = bond
            bonds.append({
                "entity1": entity_ids[first["chain_id"]],
                "position1": str(first["res_id"]),
                "atom1": first["atom_name"],
                "entity2": entity_ids[second["chain_id"]],
                "position2": str(second["res_id"]),
                "atom2": second["atom_name"],
            })
    if bonds:
        record["covalent_bonds"] = bonds
    path.write_text(json.dumps([record]), encoding="utf-8")


def sample_files(folder: Path, name: str, rank: int) -> tuple[Path, Path, Path]:
    return (
        folder / f"{name}_sample_{rank}.cif",
        folder / f"{name}_summary_confidence_sample_{rank}.json",
        folder / f"{name}_full_data_sample_{rank}.json",
    )


def discover(folder: Path) -> list[tuple[int, Path, Path, Path]]:
    samples = []
    for path in folder.glob("*_sample_*.cif"):
        match = re.fullmatch(r"(.+)_sample_(\d+)\.cif", path.name)
        if match:
            rank = int(match[2])
            structure, summary, confidence = sample_files(folder, match[1], rank)
            if all(item.is_file() for item in (structure, summary, confidence)):
                samples.append((rank, structure, summary, confidence))
    return sorted(samples)


def token_axes(full: dict, array: AtomArray) -> tuple[list[str], list[int]]:
    atom_tokens = np.asarray(full["atom_to_token_idx"])
    token_asym = np.asarray(full["token_asym_id"])
    if (atom_tokens.shape != (array.array_length(),) or token_asym.ndim != 1
            or atom_tokens.dtype.kind not in "iu" or token_asym.dtype.kind not in "iu"
            or (atom_tokens < 0).any() or (atom_tokens >= len(token_asym)).any()):
        raise ValueError("OpenDDE confidence atom/token axes do not match the CIF")
    residues: dict[int, tuple[str, int]] = {}
    asym_chains: dict[int, str] = {}
    for token, chain, res_id in zip(atom_tokens.tolist(), array.chain_id.tolist(), array.res_id.tolist()):
        residue = (chain, res_id)
        if residues.setdefault(token, residue) != residue:
            raise ValueError("OpenDDE confidence token crosses CIF residues")
        if asym_chains.setdefault(int(token_asym[token]), chain) != chain:
            raise ValueError("OpenDDE confidence chain axes do not match the CIF")
    if len(residues) != len(token_asym) or len(set(asym_chains.values())) != len(asym_chains):
        raise ValueError("OpenDDE confidence has unmapped tokens or ambiguous chains")
    return ([residues[index][0] for index in range(len(token_asym))],
            [residues[index][1] for index in range(len(token_asym))])
