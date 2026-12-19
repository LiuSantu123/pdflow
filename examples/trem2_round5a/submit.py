"""Submit one independent GPU job per frozen Round 5a matrix row."""
import fcntl,os,subprocess,sys,tempfile,json
from collections import Counter
from pathlib import Path
from prepare import R,setup,rows,check
D=R/'production'
ledger=D/'jobs.txt'
pending=D/'.pending'
def run(*cmd):
    env={k:v for k,v in os.environ.items() if k in ('SLURM_CONF','SLURM_CONF_SERVER','SLURM_CLUSTERS') or (not k.startswith(('SLURM_','SBATCH_')) and k not in ('CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'))}
    return subprocess.run(cmd,cwd=R,env=env,check=True,text=True,stdout=subprocess.PIPE).stdout.strip()
def args(name):
    return ['--chdir='+str(R),'--job-name=tr2_r5a_'+name,'run.sbatch',str(R),'production',name]
def main():
    mode,=sys.argv[1:]
    check(mode in ('check','queue'),'expected check or queue')
    lock=(D/'.submit.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run('sha256sum','-c','--quiet','production/SHA256SUMS')
    check(not pending.exists(),'reconcile production/.pending before retry')
    plan=json.loads((D/'executing.json').read_text())
    check(plan==json.loads((D/'menu.json').read_text())['fixed']==json.loads((D/'plan.json').read_text()),'manifest mismatch')
    check(rows(D/'matrix.csv')==rows(D/'executing.csv')==[{k:str(v) for k,v in r.items()} for r in plan],'matrix mismatch')
    check(Counter(r['group'] for r in plan)=={'C2_L14':26,'C1_L16':20,'C1_L14':16,'C3_L14':6},'quota mismatch')
    check(len(set(r['name'] for r in plan))==len(plan)==68 and all(r['n']==64 for r in plan),'coverage')
    for b in range(51,57):
        block=[x for x in plan if x['block']==b]
        check(len(block)==len({x['group'] for x in block})==4 and len(set(x['seed'] for x in block))==1,'paired block')
    lines=ledger.read_text().splitlines() if ledger.exists() else []
    j=dict(l.split() for l in lines)
    check(len(j)==len(lines)==len(set(j.values())) and list(j)==[x['name'] for x in plan[:len(j)]],'ledger mismatch')
    todo=plan[len(j):]
    active=set(run('squeue','-h','-o','%j').splitlines())
    check(not any('tr2_r5a_'+r['name'] in active for r in todo),'untracked job')
    for p in ('run.sbatch','run_hf4.sh','scripts/binder_campaign/campaign10/run_predictor_batch.sh'):
        run('bash','-n',p)
    with tempfile.TemporaryDirectory() as t:
        for r in plan:setup('production',r['name'],Path(t)/r['name'])
    for r in todo:run('sbatch','--test-only',*args(r['name']))
    print('PREFLIGHT passed. Inputs checked:',len(plan),'pending submissions:',len(todo),flush=True)
    if mode=='check':return
    for r in todo:
        name=r['name']
        pending.write_text(name+'\n')
        jid=run('sbatch','--parsable',*args(name)).split(';')[0]
        check(jid.isdigit() and jid not in j.values(),'unexpected submission ID')
        with ledger.open('a') as f:
            f.write(f'{name} {jid}\n')
            f.flush()
            os.fsync(f.fileno())
        j[name]=jid
        pending.unlink()
        print('SUBMITTED',name,jid,flush=True)
    print('Ledger coverage',len(j),flush=True)
if __name__=='__main__':main()
