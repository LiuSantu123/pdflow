"""Audit completed Round 5a outputs and regenerate final descriptive statistics."""
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
import csv, json, statistics, hashlib

R = Path(__file__).resolve().parent
P = R/'production'
O = R/'results'
O.mkdir(exist_ok=True)

def read(p):
    return json.loads(p.read_text())

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def save(name,data):
    with (O/name).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=data[0],lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def stamp(t):
    return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).isoformat(timespec='seconds')

prior=defaultdict(list)
for i in [1,2,3,4]:
    for r in rows(R.parent/f'round{i}/production/ranking.csv'):
        prior[r['cyclic_key']].append(f"R{i}/"+r['design'])
assert set(prior)=={r['cyclic_key'] for r in rows(R/'prior_rings.csv')}
jobs=dict(s.split() for s in (P/'jobs.txt').read_text().splitlines())
plan=read(P/'executing.json')
data=read(P/'consensus.json')
idx=read(P/'index.json')
ranking=rows(P/'ranking.csv')
summary=read(P/'summary.json')
assert len(jobs)==len(set(jobs.values()))==len(plan)==68
assert set(jobs)==set(summary['finished'])=={x['name'] for x in plan}
assert set(data)==set(idx)=={x['design'] for x in ranking}
assert len(data)==len(ranking)==sum(x['n'] for x in plan)==4352
for x in ranking:
    assert all(str(v)==x[k] for k,v in data[x['design']].items())
samples=Counter()
timings=[]
flags=Counter()
all_ids=set()
seen={}
for x in plan:
    n=x['name']
    jid=jobs[n]
    w=P/'runs'/jid/n
    assert all((w/k).is_file() for k in ('DONE','COMPLETE','rf/DONE','opendde2/DONE','highfold4/DONE'))
    assert all(not (w/k).exists() for k in ('_archive','_inputs','jax_cache','opendde2/_raw','highfold4/_raw'))
    t={k:float(v) for k,v in (l.split() for l in (w/'timing.txt').read_text().splitlines())}
    timings.append((t['start'],t['finished'],t['finished']-t['start']))
    local=read(w/'consensus.json')
    assert len(local)==x['n']==64 and not (set(local)&all_ids)
    all_ids.update(local)
    assert read(w/'input_audit.json')['job']==x
    rf=rows(w/'rf/ranking.csv')
    qc=rows(w/'rf/reference_qc.csv')
    assert len(rf)==len(qc)==64
    flags['rf_disulfide_short']+=sum(float(i['SS51_60_A'])<1.8 for i in rf)
    flags['reference_clash']+=sum(i['ref_clash']=='True' for i in qc)
    ref={i['design_id']:i for i in qc}
    tables={}
    for m,k in [('opendde2',2),('highfold4',3)]:
        d=w/m
        tables[m]=tab=read(d/'summary.json')['designs']
        assert set(tab)==set(local)==set(read(d/'index.json'))=={r['design'] for r in rows(d/'ranking.csv')}
        assert len(list((d/'structures').iterdir()))==len(list((d/'confidences').iterdir()))==64
        for key,r in tab.items():
            assert len(r['samples'])==k
            samples[m]+=len(r['samples'])
            for part in ['structure','confidence']:
                assert digest(d/r[part])==r[part+'_sha256'],(key,m,part)
            assert r['iptm']==data[key][m+'_iptm']
    for key,v in local.items():
        z=data[key]
        assert z==dict(v,slurm_job=jid,run=str(w.relative_to(P)))
        assert z['name']==n and z['group']==x['group'] and z['block']==x['block']
        seq=z['sequence']
        assert len(seq)==x['length'] and min(seq[i:]+seq[:i] for i in range(len(seq)))==z['cyclic_key']
        assert z['min_iptm']==min(z[m+'_iptm'] for m in tables)
        common=set(z['hotspots'].split())
        for m,tab in tables.items():
            b=tab[key]
            a,=[a for a in b['samples'] if a['rank']==b['best_sample']]
            common={s for s in common if a['hotspot_distances_angstrom'][s[1:]]<=5}
        assert set(z['shared_hotspots_5a'].split())==common
        assert z['strict_pose']==(z['highfold4_strict_amide_geometry'] and z['refold_aligned_peptide_ca_rmsd_angstrom']<=3)
        assert z['joint_hit']==(z['strict_pose'] and z['both_closed'] and z['min_iptm']>=.8 and bool(common))
        q=ref[idx[key]['rf_id']]
        z.update(length=len(seq),site=x['group'].split('_')[0],stage=x['stage'],prior_records=' '.join(prior.get(z['cyclic_key'],[])),
                 rf_reference_clash=q['ref_clash'], rf_reference_min_A=q['ref_min_A'])
        seen[key]=z
assert all_ids==set(data)
a=list(data.values())

def keys(xs):
    return {v['cyclic_key'] for v in xs}

def stats(xs):
    hits=[z for z in xs if z['joint_hit']]
    high=[z for z in xs if z['min_iptm']>=.8]
    return dict(n=len(xs),unique_rings=len(keys(xs)),new_unique_rings=len(keys(xs)-prior.keys()),
        dual_070=sum(z['min_iptm']>=.7 for z in xs),dual_080=len(high),dual_080_pct=round(100*len(high)/len(xs),3),
        unique_dual_080=len(keys(high)),new_unique_dual_080=len(keys(high)-prior.keys()),
        dual_090=sum(z['min_iptm']>=.9 for z in xs),dual_gt090=sum(z['min_iptm']>.9 for z in xs),
        both_closed=sum(z['both_closed'] for z in xs),strict_amide=sum(z['highfold4_strict_amide_geometry'] for z in xs),
        strict_pose=sum(z['strict_pose'] for z in xs),dual_080_strict_pose_closed=sum(z['strict_pose'] and z['both_closed'] for z in high),
        joint_hits=len(hits),joint_pct=round(100*len(hits)/len(xs),3),unique_joint_hits=len(keys(hits)),
        new_unique_joint_hits=len(keys(hits)-prior.keys()),joint_all_prompts=sum(set(z['shared_hotspots_5a'].split())==set(z['hotspots'].split()) for z in hits),
        joint_dual_ipsae_060=sum(z['min_ipSAE']>=.60 for z in hits))
total=stats(a)
for k in summary.keys()&total.keys():assert summary[k]==total[k]
assert total['n']==summary['attempts']
for kind in ('group','length','site','stage','name'):
    out=[]
    for label in sorted({v[kind] for v in a}):
        xs=[v for v in a if v[kind]==label]
        out.append({kind:label,**stats(xs)})
        if kind=='group':
            out[-1]['hotspots']=xs[0]['hotspots']
            for b in range(51,57):
                sub=[z for z in xs if z['block']==b]
                assert len(sub)==64
                out[-1][f'b{b}_joint']=sum(z['joint_hit'] for z in sub)
            out[-1]['paired_joint']=sum(z['joint_hit'] for z in xs if z['block'] in range(51,57))
            out[-1]['paired_dual080']=sum(z['min_iptm']>=.8 for z in xs if z['block'] in range(51,57))
    save('by_'+kind+'.csv',out)
hits=sorted([v for v in a if v['joint_hit']],key=lambda v:(-v['min_iptm'],-v['min_ipSAE'],v['refold_aligned_peptide_ca_rmsd_angstrom'],v['design']))
save('joint_records.csv',hits)
save('dual_080_records.csv',[v for v in a if v['min_iptm']>=.8])
groups=defaultdict(list)
for v in hits:groups[v['cyclic_key']].append(v)
new=[]
for ring,matches in groups.items():
    if ring in prior:continue
    z=matches[0]
    row={k:z[k] for k in ['design','sequence','length','group','opendde2_iptm','highfold4_iptm','min_iptm','min_ipSAE','refold_aligned_peptide_ca_rmsd_angstrom','shared_hotspots_5a','rf_reference_clash','rf_reference_min_A','cyclic_key']}
    row.update(joint_record_count=len(matches),source_designs=' '.join(r['design'] for r in matches))
    for m in tables:row[m+'_cif']=str(Path('../production')/z['run']/m/'structures'/(z['design']+'_model.cif'))
    new.append(row)
save('new_unique_joint.csv',new)
assert len(new)==total['new_unique_joint_hits']
start=min(t[0] for t in timings);end=max(t[1] for t in timings)
report=dict(completed=len(timings),started=stamp(start),finished=stamp(end),elapsed_s=round(end-start,2),
    mean_job_s=round(statistics.mean(t[2] for t in timings),2),samples=dict(samples),best_structure_confidence_pairs=2*len(a),
    **total,**flags,new_joint_both_ipsae_060=sum(z['min_ipSAE']>=.6 for z in new),
    new_joint_reference_clash=sum(z['rf_reference_clash']=='True' for z in new))
(O/'final.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
