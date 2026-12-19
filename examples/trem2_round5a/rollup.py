"""Publish run-wide coverage and consensus atomically as jobs finish."""
from prepare import R, rows, write, check
from finalize import savecsv, read
import fcntl
import os
import sys


def publish(stage):
    d = R / stage
    with (d / '.aggregate.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jobs = dict(line.split() for line in (d / 'jobs.txt').read_text().splitlines())
        plan = read(d / 'executing.json')
        agg = []
        finished = []
        ids = {}
        for item in plan:
            name = item['name']
            if name not in jobs:
                continue
            w = d / 'runs' / jobs[name] / name
            if not (w / 'DONE').exists():
                continue
            data = read(w / 'consensus.json')
            src = read(w / 'index.json')
            check(len(data) == item['n'] and data.keys() == src.keys(), name)
            for design, row in data.items():
                check(design not in ids and row['group'] == item['group'], design)
                row.update(slurm_job=jobs[name], run=str(w.relative_to(d)))
                ids[design] = {**src[design], 'run': row['run']}
                agg.append(row)
            finished.append(name)
        agg.sort(key=lambda r: (r['topology'] != 'cyclic', not r['both_closed'], -r['min_iptm'], -r['min_ipSAE']))
        cyclic = [r for r in agg if r['topology'] == 'cyclic']
        stats = dict(finished=finished, jobs=len(plan), attempts=len(agg),
                     unique_rings=len({r['cyclic_key'] for r in cyclic}),
                     both_closed=sum(r['both_closed'] for r in cyclic),
                     strict_amide=sum(r['highfold4_strict_amide_geometry'] for r in cyclic),
                     blocks=sorted({item['block'] for item in plan}))
        prior = {row['cyclic_key'] for row in rows(R/'prior_rings.csv')}
        hits = {r['cyclic_key'] for r in cyclic if r['joint_hit']}
        stats.update(dual_080=sum(r['min_iptm']>=0.80 for r in cyclic),
                     strict_pose=sum(r['strict_pose'] for r in cyclic),
                     joint_hits=sum(r['joint_hit'] for r in cyclic),
                     unique_joint_hits=len(hits), new_unique_joint_hits=len(hits-prior),
                     planned_attempts=sum(x['n'] for x in plan))
        # Report independent scaling records separately from paired comparisons.
        comparison_keys = {r['cyclic_key'] for r in cyclic if r['block'] <= 56}
        stats['by_group'] = {}
        for group in sorted({item['group'] for item in plan}):
            group_stats = {}
            for label, match in [('comparison', lambda b: b <= 56), ('scale', lambda b: b > 56),
                                 ('all', lambda b: True)]:
                subset = [r for r in cyclic if r['group']==group and match(r['block'])]
                group_hits = [r for r in subset if r['joint_hit']]
                rings = {r['cyclic_key'] for r in group_hits} - prior
                group_stats[label] = dict(n=len(subset), dual_080=sum(r['min_iptm']>=.8 for r in subset),
                    joint_hits=len(group_hits), new_unique_joint_hits=len(rings),
                    joint_pct=round(100*len(group_hits)/len(subset),3) if subset else None)
                if label=='scale':
                    group_stats[label]['unseen_in_comparison'] = len(rings-comparison_keys)
            stats['by_group'][group] = group_stats
        if agg:
            for name, value in [('index.json', ids), ('consensus.json', {r['design']: r for r in agg}),
                                ('summary.json', stats), ('ranking.csv', agg)]:
                temp = d / ('.' + name + '.tmp')
                (savecsv if name.endswith('csv') else write)(temp, value)
                os.replace(temp, d / name)
        print('finished', len(finished), 'of', len(plan), 'designs', len(agg),
              'both_closed', stats['both_closed'], flush=True)


if __name__ == '__main__':
    publish(sys.argv[1])
