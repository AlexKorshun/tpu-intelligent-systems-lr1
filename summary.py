import json,math
from statistics import median,linear_regression
from pathlib import Path

def read(folder):
    return [json.loads(line) for line in (Path(folder)/'results.jsonl').read_text(encoding='utf8').splitlines()]

def summarize(rows,c):
    stats={}
    for k,(x,y,clients,n) in enumerate(c['cases']):
        group=[r for r in rows if not r['warm'] and r['case']==k]
        ok=[r for r in group if r['status']=='ok']
        assert len(group)==n and len({r['id'] for r in group})==n
        key=str(k)
        elapsed=max(r['end'] for r in group)-min(r['t0'] for r in group)
        hits=sum(r['ttft']<=c['ttft_limit_ms'] and r['tpot']<=c['tpot_limit_ms'] for r in ok)
        out=dict(x=x,y=y,clients=clients,n=n,ok=len(ok),seconds=elapsed,
            tok_s=sum(r['pout'] for r in ok)/elapsed,rps=len(ok)/elapsed,
            goodput=hits/elapsed,hits=hits,passed=0)
        stats[key]=out
        if not ok:continue
        for metric in ('ttft','tpot','total'):
            values=[r[metric] for r in ok]
            out[metric]=median(values)
            out[metric+'_min']=min(values)
            out[metric+'_max']=max(values)
        out['prefill']=1000*x/out['ttft']
        if len(ok)>=math.ceil(.9*n):
            out['p90']=sorted(r['ttft'] for r in ok)[math.ceil(.9*n)-1]
            out['passed']=int(len(ok)==n and out['p90']<=c['ttft_limit_ms'] and out['tpot']<=c['tpot_limit_ms'])
    if c['series']=='output' and all('total' in d for d in stats.values()):
        slope,intercept=linear_regression([d['y']-1 for d in stats.values()],[d['total'] for d in stats.values()])
        stats['fit']=dict(slope=slope,intercept=intercept)
    if c['series'] in ('check','cache'):
        records=[r for r in rows if not r['warm']]
        if all(r['status']=='ok' for r in records):
            stats['repeat']=dict(equal=int(len(set(r['text'] for r in records))==1),
                                 speedup=records[0]['ttft']/records[1]['ttft'])
    return stats
