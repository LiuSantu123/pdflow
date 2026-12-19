"""Build a fixed 68-job Round 5a matrix from the verified Round 4 inputs."""
from collections import Counter
from pathlib import Path
import csv, hashlib, json, shutil

R=Path(__file__).resolve().parent
P=R/'production'
prev=R.parent/'round4'
quotas={'C2_L14':26,'C1_L16':20,'C1_L14':16,'C3_L14':6}
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def dump(p,data):p.write_text(json.dumps(data,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not any((P/n).exists() for n in ('jobs.txt','.pending','SHA256SUMS'))
tm=R/'assets/hf4/templates.json'
maps=json.loads((prev/'assets/hf4/templates.json').read_text())
assert len(maps)==4
for m in maps:
    old=Path(m['mmcifPath'])
    dest=R/'assets/hf4/templates'/old.name
    assert digest(old)==digest(dest)
    m['mmcifPath']=str(dest)
dump(tm,maps)
configs={x['group']:x for x in json.loads((prev/'production/executing.json').read_text())}
for g in quotas:
    row=configs[g]
    src=prev/'production'/row['input']
    assert digest(src)==row['sha256'] and row['n']==64
    shutil.copyfile(src,P/row['input'])
prior=set();hits=set();seeds=set();names=set()
for rd,n in enumerate([2496,2304,5632,4480],1):
    rows=read(R.parent/f'round{rd}/production/ranking.csv')
    assert len(rows)==n
    for r in rows:
        k=r['cyclic_key'];prior.add(k);seeds.add(int(r['rf_seed']));names.add(r['design'])
        if (rd<3 and float(r['min_iptm'])>=.80) or (rd>=3 and r['joint_hit']=='True'):hits.add(k)
assert len(prior)==13515 and hits<=prior
for key,values in [('rings',prior),('hits',hits)]:
    save(R/f'prior_{key}.csv',[{'cyclic_key':k} for k in sorted(values)])
plan=[]
def add(g,b,stage):
    seed=5100000+b*1000
    assert seed not in seeds and all(f'{g}_rep{i}_b{b}' not in names for i in range(64))
    plan.append(dict(configs[g],order=len(plan)+1,stage=stage,name=f'{g}_b{b}',block=b,seed=seed))
keys=list(quotas)
for b,shift in enumerate([0,2,1,3,0,2],51):
    for g in keys[shift:]+keys[:shift]:add(g,b,'comparison')
# Interleave the remaining independent blocks, including both lengths throughout.
extra=sorted(((i+.5)/(n-6),g) for g,n in quotas.items() for i in range(n-6))
for b,(_,g) in enumerate(extra,57):add(g,b,'scale')
assert Counter(x['group'] for x in plan)==quotas
assert len({x['name'] for x in plan})==len(plan)==68
assert len({(x['group'],x['seed']) for x in plan})==68 and len({x['seed'] for x in plan})==50
for n in ('plan','executing'):dump(P/(n+'.json'),plan)
for n in ('matrix','executing'):save(P/(n+'.csv'),plan)
dump(P/'menu.json',dict(fixed=plan,options={},flex=[]))
print('history',len(prior),'prior hits',len(hits),'quotas',quotas,'designs',sum(x['n'] for x in plan))
