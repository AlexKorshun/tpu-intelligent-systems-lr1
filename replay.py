"""Offline demonstration. Standard library only, Python >=3.10."""
import argparse,json,math
from pathlib import Path
from summary import read,summarize

def collect(root='runs'):
    runs={}
    for folder in Path(root).glob('*/'):
        meta=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
        if meta['status']!='completed':continue
        c=json.loads((folder/'config.yaml').read_text(encoding='utf8'))
        rows=read(folder)
        for r in rows:
            if r['status']!='ok':continue
            assert r['pin']==r['x'] and r['pout']==r['y']
            assert math.isclose(r['ttft'],(r['times'][0]-r['t0'])*1000)
            assert math.isclose(r['total'],r['times'][-1]-r['t0'])
            assert math.isclose(r['tpot'],1000*(r['total']-r['ttft']/1000)/(r['pout']-1))
        s=c['series']
        stats=summarize(rows,c)
        saved=json.loads((folder/'metrics.json').read_text())
        for key,d in stats.items():
            for k,v in d.items():
                assert math.isclose(v,saved[key][k],abs_tol=1e-8),(s,key,k)
        if s in runs:raise ValueError('Multiple series: select a single archive')
        runs[s]=(c,rows,stats,meta)
    return runs

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=float,help='TTFT in seconds')
    parser.add_argument('--root',default='runs')
    args=parser.parse_args()
    runs=collect(args.root)
    assert runs.keys()>={'check','input','cache','output','load','half'}
    for series in ['load','half']:
        c,rows,_,_=runs[series]
        if args.limit is not None:c['ttft_limit_ms']=args.limit*1000
        print(series,'context',c['context'],'TTFT limit (ms)',c['ttft_limit_ms'])
        print('clients  ok/n   tok/s   p90(s)  TPOT(ms) hits goodput pass')
        for d in summarize(rows,c).values():
            print('{clients:7} {ok}/{n} {tok_s:7.2f} {p90s:8.3f} {tpot:9.2f} {hits:4} {goodput:7.4f} {passed}'.format(**d,p90s=d['p90']/1000))
    r=next(r for r in runs['output'][1] if not r['warm'] and r['y']==64)
    print(r['id'],'TPOT = 1000 * (%.6f - %.6f) / %d = %.3f ms'%(r['tN'],r['t1'],r['pout']-1,r['tpot']))
    print('All saved metrics verified')

