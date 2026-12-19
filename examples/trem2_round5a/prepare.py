from pathlib import Path
import hashlib, sys, csv, json, yaml, shutil
from pdflow import predict, opendde2

R = Path(__file__).resolve().parent
A = R / 'assets'
S = R.parent / 'rfdf4_sweep'
H = A / 'hf4'


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def write(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def item_of(stage, name):
    menu = json.loads((R / stage / 'menu.json').read_text())
    plan = menu['fixed'] + sum(menu['options'].values(), []) + menu['flex']
    found, = [v for v in plan if v['name'] == name]
    return found


def setup(stage, name, w):
    item = item_of(stage, name)
    group, n, seed = item['group'], item['n'], item['seed']
    check(n % 4 == 0 and n > 0, 'batch size')
    path = R / stage / item['input']
    check(path == R / stage / 'inputs' / (group + '.cif'), 'input path')
    check(hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'CIF hash')
    length = item['length']
    wt = json.loads((A / 'source.json').read_text())['sequence']
    sites = item['hotspots_wt'].split()
    check(item['rf_hotspot_ids'].split() == [str(int(x[1:])-20) for x in sites]
          and all(wt[int(x[1:])-1] == x[0] for x in sites), 'hotspots')
    check(item['closure'] == f'P:{length}:C:1:N' and group.endswith(f'_L{length}'), 'length/closure')
    row = dict(worker=group, group=group, site=group.split('_')[0],
               hotspots_wt=item['hotspots_wt'], length=length, closure=item['closure'],
               hotspot_ids=item['rf_hotspot_ids'], input=item['input'], sha256=item['sha256'])
    w.mkdir(parents=True)
    (w / 'inputs').mkdir()
    shutil.copy(path, w / 'inputs')
    shutil.copy(S / 'backends.yaml', w)
    row.update(replicates=n, seed=seed)
    with (w / 'groups.csv').open('w') as f:
        cw = csv.DictWriter(f, fieldnames=row)
        cw.writeheader()
        cw.writerow(row)
    spec = yaml.safe_load((R / 'campaign_base.yaml').read_text())
    spec['campaign'] = f'tr2r5a_{stage}_{name}'
    spec['design'].update(num_designs=n, seed=seed)
    extra = spec['design']['extra']
    check(sum(x.startswith('num_replicates=') for x in extra) == 1
          and any(x == 'batch_size=4' for x in extra), 'campaign extras changed upstream')
    extra[[i for i, x in enumerate(extra) if x.startswith('num_replicates=')][0]] = f'num_replicates={n}'
    spec['targets'] = {'TREM2': dict(full=str(S / 'assets/6Y6C_B_as_A_21-130.cif'),
                                     sequence_file=str(A / 'wt.fasta'), design_chain='A',
                                     predict_chain='A', kind='protein', msa=str(A / 'unpaired.a3m'))}
    (w / 'campaign.yaml').write_text(yaml.safe_dump(spec, sort_keys=False))


def inputs(stage, name, w):
    item = item_of(stage, name)
    group, block = item['group'], item['block']
    rf = w / 'rf'
    spec = yaml.safe_load((rf / 'campaign.yaml').read_text())
    seq = json.loads((A / 'source.json').read_text())['sequence']
    row, = [x for x in rows(rf / 'groups.csv') if x['group'] == group]
    batch = w / '_inputs'
    for d in ('opendde2', 'msa', 'highfold4'):
        (batch / d).mkdir(exist_ok=False, parents=True)
    templates = json.loads((H / 'templates.json').read_text())
    manifest = {}
    for x in sorted(rows(rf / 'ranking.csv'), key=lambda x: int(x['sample'].split('_rep')[-1])):
        p = x['peptide']
        n = len(p)
        job = predict.build_job(rf / x['fasta'], spec, rf, batch / 'msa')
        chains = {c.id: c for c in job.chains}
        check(set(chains) == {'A', 'P'} and chains['A'].sequence == seq and chains['P'].sequence == p,
              'PdFlow query mismatch')
        job.chains = [chains['A'], chains['P']]
        job.seed = 42
        pep = chains['P']
        pep.id = 'B'
        for bond in pep.covalent_bonds:
            for end in bond:
                check(end['chain_id'] == 'P', 'unexpected chain')
                end['chain_id'] = 'B'
        design = f"{x['sample']}_b{block}"
        job.name = design
        f = batch / 'opendde2' / f'{design}.json'
        opendde2.write_input(job, f, batch / 'msa')
        obj, = json.loads(f.read_text())
        want = [dict(entity1='2', position1=str(n), atom1='C', entity2='2', position2='1', atom2='N')]
        check(obj.get('covalent_bonds', []) == want, 'bad closure')
        a, b = [v['proteinChain'] for v in obj['sequences']]
        check(a['id'] == ['A'] and b['id'] == ['B']
              and Path(a['unpairedMsaPath']).read_bytes() == (A / 'unpaired.a3m').read_bytes()
              and Path(b['unpairedMsaPath']).read_text().splitlines()[1] == p, 'msa mismatch')
        receptor = dict(id='A', sequence=seq, modifications=[], templates=templates,
                        unpairedMsaPath=str(H / 'unpaired.a3m'), pairedMsaPath=str(H / 'paired.a3m'))
        peptide = dict(id='B', sequence=p, modifications=[], unpairedMsa='', pairedMsa='', templates=[])
        entry = dict(name=design.lower(), dialect='alphafold3', version=3, modelSeeds=[42],
                     sequences=[dict(protein=receptor), dict(protein=peptide)],
                     bondedAtomPairs=[[['B', n, 'C'], ['B', 1, 'N']]])
        (batch / 'highfold4' / f'{design}.json').write_text(json.dumps(entry, indent=2) + '\n')
        manifest[design] = dict(design=design, sequence=p, group=group, name=item['name'],
                                block=block, topology='cyclic', hotspots=row['hotspots_wt'],
                                rf_id=x['design_id'], rf_path=x['path'], rf_review=x['geometry_review'],
                                rf_seed=x['seed'], cyclic_key=x['cyclic_key'],
                                bonds=obj.get('covalent_bonds', []))
    check(len(manifest) == int(row['replicates']), 'missing designs')
    write(w / 'index.json', manifest)
    write(w / 'input_audit.json', dict(job=item, n=len(manifest), receptor_length=len(seq),
          opendde2_msa_depth=(A / 'unpaired.a3m').read_text().count('>'),
          highfold4_msa_depth={k: (H / (k + '.a3m')).read_text().count('>') for k in ('paired','unpaired')},
          template_mappings=len(templates), seed=42, explicit_head_tail=True))
    print('Inputs checked:', len(manifest), flush=True)


if __name__ == '__main__':
    cmd, stage, name, path = sys.argv[1:]
    (setup if cmd == 'setup' else inputs)(stage, name, Path(path).resolve())
