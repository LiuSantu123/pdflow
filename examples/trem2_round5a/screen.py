from pathlib import Path
import sys,json
src,out,pred=sys.argv[1:]
scores={}
for path in sorted(Path(src).rglob('*_summary_confidence_sample_*.json')):
    name,rank=path.stem.split('_summary_confidence_sample_')
    v=json.loads(path.read_text())
    scores.setdefault(name,{})[rank]=dict(iptm=v['iptm'],ptm=v['ptm'],ranking=v['ranking_score'],chain_pair_iptm=v.get('chain_pair_iptm'))
assert set(scores)==set(json.loads((Path(out).parents[1]/'index.json').read_text()))
assert all(set(x)=={'0','1'} for x in scores.values())
Path(out).write_text(json.dumps(dict(predictor=pred,designs=scores),indent=2,allow_nan=False))
