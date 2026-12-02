"""Vectorized DunbrackLab ipSAE v4 (6174cf9), not the legacy ipsae_ref metric.

Reference: https://github.com/DunbrackLab/IPSAE/blob/6174cf9e71cb1bd660cc805856a18c4871a6dec3/ipsae.py
Reference license: LICENSES/IPSAE.txt.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any, Mapping, Sequence

import numpy as np

from . import structures

METHOD = "DunbrackLab/IPSAE@6174cf9e71cb1bd660cc805856a18c4871a6dec3"
DEFAULT_PAE_CUTOFF = 10.0
DEFAULT_REPORT_CUTOFFS = (10.0, 15.0, 20.0)


def validate_cutoff(cutoff: float) -> float:
    if isinstance(cutoff, (bool, np.bool_)):
        raise ValueError("ipSAE PAE cutoff must be positive and finite")
    try:
        cutoff = float(cutoff)
    except (TypeError, ValueError) as exc:
        raise ValueError("ipSAE PAE cutoff must be positive and finite") from exc
    if not np.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("ipSAE PAE cutoff must be positive and finite")
    return cutoff


def report_cutoffs(primary: float, configured: Sequence[float] = DEFAULT_REPORT_CUTOFFS) -> tuple[float, ...]:
    if not isinstance(configured, (list, tuple)):
        raise ValueError("score.ipsae_report_cutoffs must be a list of positive finite cutoffs")
    return tuple(sorted({validate_cutoff(primary), *(validate_cutoff(item) for item in configured)}))


def cutoff_key(cutoff: float) -> str:
    """Canonical JSON/CSV identifier (e.g. 15.0 Å -> '15')."""
    return repr(float(cutoff)).removesuffix(".0")


def _residue_d0(length: np.ndarray, floor: float) -> np.ndarray:
    return np.maximum(floor, 1.24 * np.cbrt(np.maximum(length, 26) - 15) - 1.8)


def _scalar_d0(length: int, floor: float) -> float:
    # Upstream v4 uses a different lower-bound rule for the scalar variants.
    return max(floor, 1.24 * (length - 15) ** (1 / 3) - 1.8) if length > 27 else floor


def _direction(block: np.ndarray, row_indices: np.ndarray, cutoff: float, floor: float) -> dict[str, Any]:
    good = block < cutoff
    row_n = good.sum(axis=1)
    n0chn = sum(block.shape)
    n0dom = int(np.count_nonzero(row_n) + np.count_nonzero(good.any(axis=0)))
    d0chn, d0dom = _scalar_d0(n0chn, floor), _scalar_d0(n0dom, floor)
    d0res = _residue_d0(row_n, floor)

    def row_scores(d0: float | np.ndarray) -> np.ndarray:
        terms = 1.0 / (1.0 + np.square(block / d0))
        return np.divide(np.sum(terms, where=good, axis=1), row_n,
                         out=np.zeros(block.shape[0]), where=row_n > 0)

    local = row_scores(d0res[:, None])
    winner = int(np.argmax(local))
    return {
        "ipsae": float(local[winner]),
        "ipsae_d0chn": float(row_scores(d0chn).max()),
        "ipsae_d0dom": float(row_scores(d0dom).max()),
        "n0res": int(row_n[winner]), "n0chn": n0chn, "n0dom": n0dom,
        "d0res": float(d0res[winner]), "d0chn": d0chn, "d0dom": d0dom,
        "aligned_token_index": int(row_indices[winner]) if row_n[winner] else None,
    }


def score_pairs(
    pae: np.ndarray, chains: Mapping[str, list[int]], cutoff: float = DEFAULT_PAE_CUTOFF,
    *, nucleic_acid_chains: frozenset[str] = frozenset(),
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return primary and supplementary scores for each unordered polymer pair.

    Direction follows the supplied PAE axes: row (aligned residue) to column
    (scored residue). Only PAE, not distance, masks terms in upstream ipSAE.
    """
    cutoff = validate_cutoff(cutoff)
    return score_pairs_by_cutoff(pae, chains, (cutoff,), nucleic_acid_chains=nucleic_acid_chains)[cutoff]


def score_pairs_by_cutoff(
    pae: np.ndarray, chains: Mapping[str, list[int]], cutoffs: Sequence[float],
    *, nucleic_acid_chains: frozenset[str] = frozenset(),
) -> dict[float, dict[tuple[str, str], dict[str, Any]]]:
    """Run the complete directional calculation at each cutoff using the same PAE blocks."""
    results: dict[float, dict[tuple[str, str], dict[str, Any]]] = {validate_cutoff(c): {} for c in cutoffs}
    pae = np.asarray(pae, dtype=np.float64)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1] or not np.isfinite(pae).all() or (pae < 0).any():
        raise ValueError("ipSAE requires a finite, non-negative square PAE matrix")
    groups = {name: np.asarray(ids, dtype=np.intp) for name, ids in chains.items()}
    used = [i for ids in chains.values() for i in ids]
    if (any(not ids.size for ids in groups.values()) or len(used) != len(set(used))
        or any(i < 0 or i >= len(pae) for i in used)):
        raise ValueError("ipSAE chain mapping must use unique, non-empty groups of valid PAE indices")

    for a, b in combinations(groups, 2):
        ai, bi = groups[a], groups[b]
        floor = 2.0 if {a, b} & nucleic_acid_chains else 1.0
        ab, ba = pae[np.ix_(ai, bi)], pae[np.ix_(bi, ai)]
        for cutoff, pairs in results.items():
            forward = _direction(ab, ai, cutoff, floor)
            reverse = _direction(ba, bi, cutoff, floor)
            pairs[a, b] = {
                key: max(forward[key], reverse[key]) for key in ("ipsae", "ipsae_d0chn", "ipsae_d0dom")
            }
            pairs[a, b]["directions"] = {f"{a}->{b}": forward, f"{b}->{a}": reverse}
    return results


def polymer_token_groups(
    array: structures.AtomArray,
    token_chains: list[str], token_res_ids: list[int], *, atomized: bool,
) -> tuple[dict[str, list[int]], frozenset[str]]:
    """Resolve explicit confidence axes to one representative token per polymer residue.

    `atomized` handles native AF3 atom-token expansion at modified residues:
    use the Cα/C1′ offset in mmCIF atom order. Ligands/ions are not polymers.
    The ESMFold2 caller converts its zero-based residue_index before mapping.
    """
    if len(token_chains) != len(token_res_ids):
        raise ValueError("ipSAE token-chain and residue-ID arrays differ in size")
    by_residue: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, key in enumerate(zip(token_chains, token_res_ids)):
        by_residue[key].append(index)
    atoms: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, key in enumerate(zip(array.chain_id.tolist(), array.res_id.tolist())):
        atoms[key].append(index)
    groups: dict[str, list[int]] = defaultdict(list)
    nucleic: set[str] = set()
    matched: set[tuple[str, int]] = set()
    for (chain, res_id), atom_ids in atoms.items():
        name = str(array.res_name[atom_ids[0]]).upper()
        names = [str(array.atom_name[i]) for i in atom_ids]
        atom_set = set(names)
        is_nucleic = name in structures.DNA_RESIDUES | structures.RNA_RESIDUES or (
            {"C1'", "C3'", "C4'"} <= atom_set
        )
        is_protein = name in structures.PROTEIN_RESIDUES or {"N", "CA", "C", "O"} <= atom_set
        if not (is_nucleic or is_protein):
            continue
        if is_nucleic:
            nucleic.add(chain)
        representatives = {"C1'", "C1*"} if is_nucleic else {"CA"}
        offsets = [offset for offset, atom_name in enumerate(names) if atom_name in representatives]
        ids = by_residue.get((chain, res_id), [])
        if len(offsets) != 1 or not ids:
            raise ValueError(f"ipSAE cannot map polymer residue {chain}:{res_id} to its PAE token")
        if len(ids) == 1:
            groups[chain].append(ids[0])
        elif atomized and len(ids) == len(atom_ids):
            groups[chain].append(ids[offsets[0]])
        else:
            raise ValueError(f"ipSAE cannot disambiguate the PAE tokens for {chain}:{res_id}")
        matched.add((chain, res_id))

    if not atomized and (sum(map(len, groups.values())) != len(token_chains)):
        raise ValueError("ipSAE ESMFold2 token axes contain unmapped residues")
    if any(chain in groups and (chain, res_id) not in matched for chain, res_id in by_residue):
        raise ValueError("ipSAE PAE token axes contain unknown residue IDs on a polymer chain")

    # mmCIF groups identify the residue; use PAE axis order for maxima/tie-breaking.
    return {chain: sorted(indices) for chain, indices in groups.items()}, frozenset(nucleic)
