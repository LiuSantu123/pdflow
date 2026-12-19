"""Read-only matrix, scheduler, and filesystem coverage check. Does not rely on sacct."""
import json
from collections import Counter
from pathlib import Path
import subprocess

D=Path(__file__).resolve().parent/'production'
def status():
    plan=json.loads((D/'executing.json').read_text())
    names={r['name'] for r in plan}
    entries=(D/'jobs.txt').read_text().splitlines() if (D/'jobs.txt').is_file() else []
    ids=dict(x.split() for x in entries)
    if len(entries)!=len(ids) or len(set(ids.values()))!=len(ids) or not set(ids)<=names:
        raise ValueError('Duplicate or unknown entries in jobs.txt')
    queue=subprocess.check_output(['squeue','--noheader','-o','%i|%j|%T|%M|%C|%m|%b'],text=True)
    active={line.split('|')[0]:line.split('|')[1:] for line in queue.splitlines() if line}
    states=Counter()
    running=[]
    inspect=[]
    for name,jid in ids.items():
        w=D/'runs'/jid/name
        if jid in active:
            label,state,elapsed,cpu,mem,gres=active[jid]
            if label!='tr2_r5a_'+name or (cpu,mem,gres)!=('8','64G','gres:gpu:1'):
                inspect.append((name,jid,label,cpu,mem,gres))
            if state=='RUNNING':
                stamps=(w/'timing.txt').read_text().splitlines() if (w/'timing.txt').is_file() else []
                stage=stamps[-1].split()[0] if stamps else 'start-up'
                if stage=='start':
                    count=len(list((w/'rf/design_runs').rglob('*.cif')))
                elif stage=='prepared':
                    count=len(list((w/'opendde2/_raw').glob('*/seed_42/predictions/*_sample_0.cif')))
                elif stage=='opendde2':
                    count=len(list((w/'highfold4/_raw').glob('*/*_ranking_scores.csv')))
                else:
                    count=None
                running.append(dict(id=jid,name=name,elapsed=elapsed,last_stamp=stage,stage_outputs=count))
        elif (w/'COMPLETE').exists():
            state='COMPLETE'
        else:
            state='CHECK_LOG'
            inspect.append((name,jid))
        states[state]+=1
    summary=json.loads((D/'summary.json').read_text()) if (D/'summary.json').exists() else {}
    summary.pop('finished',None)
    print(json.dumps(dict(planned=len(plan),submitted=len(ids),not_submitted=len(names-set(ids)),
        status=states,running=running,inspect=inspect,rollup=summary),indent=2))
if __name__=='__main__':
    status()
