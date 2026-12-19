"""Finalize one Round 5a job: OpenDDE2 + HighFold4 best-sample collection, consensus, cleanup.

Only the native top-ranked sample per predictor is retained, with its full confidence json
(pLDDT/PAE). Raw predictor output and prepared inputs are moved to _archive, verified, deleted.
"""
import csv
import math
import shutil
import sys
import time
import json
import hashlib
from pathlib import Path

import gemmi
import numpy as np
from pdflow.ipsae import score_pairs

from prepare import check, write, rows, A, R

MODELS = ('opendde2', 'highfold4')


def read(f):
    return json.loads(f.read_text())


def savecsv(p, rs):
    with p.open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rs[0])
        wr.writeheader()
        wr.writerows(rs)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def chain_sequence(chain):
    return ''.join(gemmi.find_tabulated_residue(residue.name).one_letter_code for residue in chain)


def sample_metrics(path, sequence, target, sites):
    structure = gemmi.read_structure(str(path))
    model = structure[0]
    if len(model) != 2 or chain_sequence(model['A']) != target or chain_sequence(model['B']) != sequence:
        raise ValueError(f'Sequence or chain order does not match manifest: {path}')
    receptor, peptide = model['A'], model['B']
    head, tail = peptide[0], peptide[-1]
    head_n = head.sole_atom('N').pos
    tail_c = tail.sole_atom('C').pos
    distance = head_n.dist(tail_c)
    omega = math.degrees(gemmi.calculate_dihedral(tail.sole_atom('CA').pos, tail_c, head_n,
                                                head.sole_atom('CA').pos))
    if not math.isfinite(distance) or not math.isfinite(omega):
        raise ValueError(f'Invalid terminal geometry: {path}')
    endpoints = {(head.seqid.num, 'N'), (tail.seqid.num, 'C')}
    explicit = any(
        link.type == gemmi.ConnectionType.Covale
        and link.partner1.chain_name == link.partner2.chain_name == 'B'
        and {(partner.res_id.seqid.num, partner.atom_name) for partner in (link.partner1, link.partner2)} == endpoints
        for link in structure.connections
    )
    binder_atoms = np.array([[atom.pos.x, atom.pos.y, atom.pos.z]
                             for residue in peptide for atom in residue if not atom.is_hydrogen()])
    distances = {}
    for residue in receptor:
        if residue.seqid.num in sites:
            points = np.array([[atom.pos.x, atom.pos.y, atom.pos.z] for atom in residue if not atom.is_hydrogen()])
            distances[residue.seqid.num] = round(float(np.linalg.norm(
                points[:, None] - binder_atoms[None, :], axis=-1).min()), 3)
    if set(distances) != sites:
        raise ValueError(f'Unexpected target hotspot numbering: {path}')
    return {
        'peptide_has_OXT': any(atom.name == 'OXT' for atom in tail),
        'head_tail_angstrom': round(distance, 3), 'head_tail_distance_in_range': 1.03 <= distance <= 1.63,
        'head_tail_omega_degrees': round(omega, 2), 'native_cif_head_tail_bond': explicit,
        'hotspot_contacts_5a': sum(distance <= 5 for distance in distances.values()),
        'hotspot_distances_angstrom': distances,
    }


def aligned_pose_metrics(reference_path, mobile_path):
    def coordinates(path):
        model = gemmi.read_structure(str(path))[0]
        chains = [{res.seqid.num: tuple(res.sole_atom('CA').pos) for res in model[chain]}
                  for chain in ('A', 'B')]
        return chains

    ref_receptor, ref_peptide = coordinates(reference_path)
    mob_receptor, mob_peptide = coordinates(mobile_path)
    receptor_ids = list(range(21, 131))
    if ref_peptide.keys() != mob_peptide.keys():
        raise ValueError('Models have different peptide residue numbering')
    fixed = np.asarray([ref_receptor[number] for number in receptor_ids])
    mobile = np.asarray([mob_receptor[number] for number in receptor_ids])
    fixed_center, mobile_center = fixed.mean(axis=0), mobile.mean(axis=0)
    left, _, right = np.linalg.svd((mobile - mobile_center).T @ (fixed - fixed_center))
    correction = np.diag([1, 1, np.linalg.det(left @ right)])
    rotation = left @ correction @ right

    def rmsd(fixed_coords, mobile_coords):
        delta = (mobile_coords - mobile_center) @ rotation + fixed_center - fixed_coords
        return round(float(np.sqrt(np.mean(np.sum(delta ** 2, axis=1)))), 3)

    peptide_ids = sorted(ref_peptide)
    return {
        'refold_receptor_ca_rmsd_angstrom': rmsd(fixed, mobile),
        'refold_aligned_peptide_ca_rmsd_angstrom': rmsd(
            np.asarray([ref_peptide[number] for number in peptide_ids]),
            np.asarray([mob_peptide[number] for number in peptide_ids])),
    }


def strict_geometry(chain):
    first, last = chain[0], chain[-1]
    ca, c, o = (last.sole_atom(n).pos for n in ('CA', 'C', 'O'))
    n, b = (first.sole_atom(nm).pos for nm in ('N', 'CA'))
    a1, a2, a3 = [math.degrees(gemmi.calculate_angle(*q)) for q in ((ca, c, n), (c, n, b), (o, c, n))]
    omega = math.degrees(gemmi.calculate_dihedral(ca, c, n, b))
    plane = math.degrees(gemmi.calculate_dihedral(o, c, n, b))
    strict = (1.2 <= c.dist(n) <= 1.45 and 105 <= a1 <= 135 and 105 <= a2 <= 135 and 110 <= a3 <= 135 and
              min(abs(plane), 180 - abs(plane)) <= 30 and (abs(omega) >= 150 or (first.name == 'PRO' and abs(omega) <= 30)))
    internal = [r.sole_atom('C').pos.dist(chain[i + 1].sole_atom('N').pos) for i, r in enumerate(chain) if i + 1 < len(chain)]
    return dict(ca_c_n=round(a1, 2), c_n_ca=round(a2, 2), o_c_n=round(a3, 2), o_c_n_ca=round(plane, 2),
                strict_amide_geometry=bool(strict), internal_cn_min=round(min(internal), 3),
                internal_cn_max=round(max(internal), 3))


COMMON = ['iptm', 'ptm', 'ranking_score', 'ipSAE', 'ipSAE_A_to_B', 'ipSAE_B_to_A', 'ipAE',
          'head_tail_angstrom', 'head_tail_distance_in_range', 'head_tail_omega_degrees',
          'native_cif_head_tail_bond', 'hotspot_contacts_5a']


def collect_opendde2(w, manifest, target):
    pred = 'opendde2'
    d = w / pred
    raw = d / '_raw'
    files = {p.name: p for p in raw.rglob('*') if p.is_file() and p.parent.name == 'predictions'}
    check(len([name for name in files if name.endswith('.cif')]) == 2 * len(manifest), 'sample count')
    screen = read(d / f'screen_{pred}.json')['designs']
    check(set(screen) == set(manifest), 'screen coverage')
    results = {}
    ranked = []
    timestamps = []
    for name, info in manifest.items():
        seq = info['sequence']
        sites = {int(x[1:]) for x in info['hotspots'].split()}
        samples = []
        sources = []
        for rank in range(2):
            cif = files[f'{name}_sample_{rank}.cif']
            fullpath = files[f'{name}_full_data_sample_{rank}.json']
            summary = read(files[f'{name}_summary_confidence_sample_{rank}.json'])
            full = read(fullpath)
            pae = np.asarray(full['token_pair_pae'])
            asym = np.asarray(full['token_asym_id'])
            check(np.array_equal(asym, np.repeat([0, 1], [len(target), len(seq)]))
                  and pae.shape == (len(asym), len(asym)) and np.isfinite(pae).all(), name + ' PAE')
            check(any('plddt' in k.lower() and len(full[k]) >= len(asym) for k in full), name + ' pLDDT')
            pair = score_pairs(pae, {c: np.flatnonzero(asym == i).tolist() for i, c in enumerate('AB')})['A', 'B']
            sample = {**summary, **sample_metrics(cif, seq, target, sites), 'rank': rank,
                      'ipSAE': pair['ipsae'], 'ipSAE_A_to_B': pair['directions']['A->B']['ipsae'],
                      'ipSAE_B_to_A': pair['directions']['B->A']['ipsae'],
                      'ipAE': float(pae[asym[:, None] != asym[None, :]].mean())}
            check(sample['iptm'] == screen[name][str(rank)]['iptm'], name + ' score')
            samples.append(sample)
            sources.append((cif, fullpath))
        timestamps.append(max(p.stat().st_mtime for pair in sources for p in pair))
        best = max(samples, key=lambda r: r.get('ranking_score_raw', r['ranking_score']))
        row = dict(design=name, sequence=seq, topology=info['topology'], best_sample=best['rank'])
        for key in COMMON:
            row[key] = best[key]
        for key, rel, path in zip(['structure', 'confidence'],
                                  [f'structures/{name}_model.cif', f'confidences/{name}_confidences.json'],
                                  sources[best['rank']]):
            dest = d / rel
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            check(digest(path) == digest(dest), rel)
            row[key] = rel
            row[key + '_sha256'] = digest(dest)
        results[name] = {**row, 'samples': samples}
        ranked.append(row)
    ranked.sort(key=lambda r: (-r['iptm'], -r['ipSAE']))
    savecsv(d / 'ranking.csv', ranked)
    write(d / 'summary.json', dict(predictor=pred, designs=results, output_times=sorted(timestamps)))
    write(d / 'index.json', manifest)
    return results


def collect_highfold4(w, manifest, target):
    pred = 'highfold4'
    d = w / pred
    raw = d / '_raw'
    results = {}
    ranked = []
    timestamps = []
    for name, info in manifest.items():
        key = name.lower()
        seq = info['sequence']
        sites = {int(x[1:]) for x in info['hotspots'].split()}
        directory = raw / key
        ranking = list(csv.DictReader(open(directory / f'{key}_ranking_scores.csv')))
        check(sorted((int(r['seed']), int(r['sample'])) for r in ranking) == [(42, i) for i in range(3)], name + ' sample count')
        samples = []
        sources = []
        for rec in sorted(ranking, key=lambda r: int(r['sample'])):
            sample_id, seed = int(rec['sample']), int(rec['seed'])
            fdir = directory / f'seed-{seed}_sample-{sample_id}'
            cif, = fdir.glob('*_model.cif')
            summ, = fdir.glob('*_summary_confidences.json')
            conf, = [f for f in fdir.glob('*_confidences.json')
                     if not f.name.endswith('_summary_confidences.json')]
            confidences = read(conf)
            summary = read(summ)
            tokens = np.asarray(confidences['token_chain_ids'])
            chains = {c: np.flatnonzero(tokens == c).tolist() for c in 'AB'}
            check(len(chains['A']) == len(target) and len(chains['B']) == len(seq), name + ' chain lengths')
            pae = np.asarray(confidences['pae'])
            check(pae.shape == (len(tokens), len(tokens)) and np.isfinite(pae).all(), name + ' PAE')
            pair = score_pairs(pae, chains, cutoff=10.)['A', 'B']
            atoms = np.asarray(confidences['atom_chain_ids'])
            sample = dict(summary, **sample_metrics(cif, seq, target, sites), rank=sample_id, seed=seed,
                          ipSAE=pair['ipsae'], ipSAE_A_to_B=pair['directions']['A->B']['ipsae'],
                          ipSAE_B_to_A=pair['directions']['B->A']['ipsae'],
                          ipAE=float(pae[tokens[:, None] != tokens[None, :]].mean()),
                          peptide_plddt=round(float(np.mean(np.asarray(confidences['atom_plddts'])[atoms == 'B'])), 2),
                          ranking_score_raw=float(rec['ranking_score']))
            model = gemmi.read_structure(str(cif))[0]
            sample.update(strict_geometry(model['B']))
            samples.append(sample)
            sources.append((cif, conf))
        timestamps.append(max(p.stat().st_mtime for pair in sources for p in pair))
        best = max(samples, key=lambda r: r.get('ranking_score_raw', r['ranking_score']))
        row = dict(design=name, sequence=seq, topology=info['topology'], best_sample=best['rank'])
        for key in COMMON:
            row[key] = best[key]
        for key in ('strict_amide_geometry', 'peptide_plddt', 'ranking_score_raw', 'has_clash'):
            row[key] = best[key]
        for key, rel, path in zip(['structure', 'confidence'],
                                  [f'structures/{name}_model.cif', f'confidences/{name}_confidences.json'],
                                  sources[best['rank']]):
            dest = d / rel
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(path, dest)
            check(digest(path) == digest(dest), rel)
            row[key] = rel
            row[key + '_sha256'] = digest(dest)
        results[name] = {**row, 'samples': samples}
        ranked.append(row)
    ranked.sort(key=lambda r: (-r['iptm'], -r['ipSAE']))
    savecsv(d / 'ranking.csv', ranked)
    write(d / 'summary.json', dict(predictor=pred, designs=results, output_times=sorted(timestamps)))
    write(d / 'index.json', manifest)
    return results


def verify(w):
    index = read(w / 'index.json')
    expected = {'opendde2': 2, 'highfold4': 3}
    for sub in [w] + [w / p for p in MODELS]:
        res = read(sub / 'summary.json')['designs']
        ranking = rows(sub / 'ranking.csv')
        check(len(ranking) == len(index) and set(res) == set(index) == {x['design'] for x in ranking},
              'ranking coverage')
        if sub == w:
            continue
        check(read(sub / 'index.json') == index, sub)
        check(len(list((sub / 'structures').iterdir())) == len(list((sub / 'confidences').iterdir())) == len(index), sub)
        for k, x in res.items():
            check(len(x['samples']) == expected[sub.name], k + ' samples')
            score = 'ranking_score_raw' if sub.name=='highfold4' else 'ranking_score'
            check(x[score] == max(v[score] for v in x['samples']), k)
            for key in ('structure', 'confidence'):
                check(digest(sub / x[key]) == x[key + '_sha256'], x[key])
    check(set(read(w / 'consensus.json')) == set(index), 'consensus coverage')


def main(w):
    start = time.time()
    index = read(w / 'index.json')
    check((w / 'rf/DONE').exists() and not (w / 'DONE').exists(), 'stage')
    target = read(A / 'source.json')['sequence']
    tables = dict(opendde2=collect_opendde2(w, index, target),
                  highfold4=collect_highfold4(w, index, target))
    consensus = {}
    for name, info in index.items():
        rec = {k: info[k] for k in ['design', 'sequence', 'topology', 'group', 'name', 'block',
                                    'cyclic_key', 'rf_review', 'hotspots', 'rf_seed']}
        for pred in MODELS:
            x = tables[pred][name]
            for k in COMMON[3:]:
                rec[pred + '_' + k] = x[k]
            rec[pred + '_iptm'] = x['iptm']
            rec[pred + '_ptm'] = x['ptm']
        for k in ('iptm', 'ipSAE'):
            rec['min_' + k] = min(tables[p][name][k] for p in MODELS)
        rec['both_closed'] = all(tables[p][name]['head_tail_distance_in_range'] for p in MODELS)
        rec['highfold4_strict_amide_geometry'] = tables['highfold4'][name]['strict_amide_geometry']
        rec['highfold4_peptide_plddt'] = tables['highfold4'][name]['peptide_plddt']
        rec.update(aligned_pose_metrics(*(w / p / tables[p][name]['structure'] for p in MODELS)))
        contacts = []
        for pred in MODELS:
            result = tables[pred][name]
            sample, = [s for s in result['samples'] if s['rank']==result['best_sample']]
            contacts.append({int(i) for i, dist in sample['hotspot_distances_angstrom'].items() if dist<=5.0})
        rec['shared_hotspots_5a'] = ' '.join(site for site in info['hotspots'].split()
                                             if int(site[1:]) in contacts[0] & contacts[1])
        rec['strict_pose'] = rec['highfold4_strict_amide_geometry'] and rec['refold_aligned_peptide_ca_rmsd_angstrom']<=3
        rec['joint_hit'] = (rec['min_iptm']>=0.80 and rec['both_closed'] and rec['strict_pose']
                            and bool(rec['shared_hotspots_5a']))
        consensus[name] = rec
    table = sorted(consensus.values(), key=lambda r: (r['topology'] != 'cyclic', -r['min_iptm'], -r['min_ipSAE']))
    write(w / 'consensus.json', consensus)
    savecsv(w / 'ranking.csv', table)
    write(w / 'summary.json', dict(designs=consensus, n=len(table),
                                  cyclic=sum(r['topology'] == 'cyclic' for r in table),
                                  both_closed=sum(r['both_closed'] and r['topology'] == 'cyclic' for r in table)))
    verify(w)
    archive = w / '_archive'
    archive.mkdir()
    for p in MODELS + ('inputs',):
        (w / p / '_raw' if p != 'inputs' else w / '_inputs').rename(archive / p)
    if (w / 'jax_cache').exists():
        (w / 'jax_cache').rename(archive / 'jax_cache')
    verify(w)
    shutil.rmtree(archive)
    for p in MODELS:
        (w / p / 'DONE').touch()
    (w / 'DONE').touch()
    print(w, len(index), 'verified and archived, elapsed', time.time() - start, flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
