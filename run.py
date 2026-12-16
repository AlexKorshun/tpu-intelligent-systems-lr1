"""Run one predeclared series. From LR0: clean Git check, UTC metadata, SQLite tracking."""
import hashlib,json,platform,subprocess as sp,sys,time,traceback,threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
import mlflow,requests,yaml
from client import Meter,metrics
from summary import read,summarize

def now():
    return datetime.now(timezone.utc).isoformat()

def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def command(c):
    return ['bin/llama-server.exe','-m','weights.gguf','-a',c['model'],'-ngl','0',
            '-c',str(c['context']),'-np',str(c['slots']),'-t',str(c['threads']),
            '-tb',str(c['threads']),'--no-kv-unified','--jinja',
            '--cache-prompt' if c['cache'] else '--no-cache-prompt',
            '--host','127.0.0.1','--port','8080']

def prepare(m,c):
    jobs=[]
    series=c['series']
    for case,(x,y,clients,count) in enumerate(c['cases']):
        for i in range(count):
            uid=f'{series}-{case}-{i:02}'
            tag='repeat' if series in ('cache','check') else f'{case}{i:02}'
            offset=1600*i if series in ('load','half') else 0
            jobs.append(dict(id=uid,case=case,warm=False,x=x,y=y,clients=clients,
                             messages=m.build(tag,x,offset)))
    assert jobs and len({j['id'] for j in jobs})==len(jobs)
    return jobs

def measure(folder,c,book):
    meter=Meter(c,book)
    jobs=prepare(meter,c)
    save(folder/'requests.json',jobs)
    lock=threading.Lock()
    def send(job):
        r=meter.timed_chat(job['messages'],job['y'])
        if r.get('pin')!=job['x'] and not r['error']:
            r.update(status='error',error='Wrong prompt length')
        r.update({k:v for k,v in job.items() if k!='messages'})
        with lock:
            with (folder/'results.jsonl').open('a',encoding='utf8') as f:
                print(json.dumps(r,ensure_ascii=False),file=f)
            print(r['id'],r['status'],r.get('pin'),r.get('pout'),r.get('ttft'),r['error'],flush=True)
        return r
    for case,(_,_,clients,_) in enumerate(c['cases']):
        warm=send(dict(id=f'warm-{case}',case=case,warm=True,x=128,y=16,clients=1,
                       messages=meter.build(f'warm{case}',128,0)))
        if warm['status']!='ok':
            raise RuntimeError(warm)
        with ThreadPoolExecutor(clients) as pool:
            list(pool.map(send,[j for j in jobs if j['case']==case]))

def run(name):
    if sp.check_output(['git','status','--porcelain']).strip():
        raise RuntimeError('Uncommitted files: final run blocked')
    commit=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
    cfg=Path('configs',name+'.yaml')
    c={**yaml.safe_load(Path('endpoint.yaml').read_text()),**yaml.safe_load(cfg.read_text())}
    src=json.loads(Path('data/manifest.json').read_text())['lr1']
    book=Path(src['file'])
    assert digest(book)==src['sha256'] and digest('weights.gguf')==c['sha256']
    assert name==c['series'] and c['cases'] and all(min(row)>0 for row in c['cases'])
    assert c['slots']>=max(row[2] for row in c['cases'])
    assert max(row[0]+row[1] for row in c['cases'])<=c['context']//c['slots']
    test=metrics(0,.4,2.4,101)
    assert test['ttft']==400 and test['tpot']==20
    cmd=command(c)
    tags=dict(lab='LR1',series=name,commit=commit,model=c['model'])
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    mlflow.set_experiment('lr1')
    with mlflow.start_run(run_name=name,tags=tags) as run:
        rid=run.info.run_id
        folder=Path('runs',rid)
        folder.mkdir(parents=True)
        meta=dict(tags,run_id=rid,status='running',start=now(),python=sys.version,os=platform.platform(),
                  versions=Path('requirements.txt').read_text().splitlines(),device='CPU i7-12700H 32 GiB DDR4-3200',
                  seed=c['generation']['seed'],endpoint=c,command=sp.list2cmdline(cmd),
                  server=sp.check_output([cmd[0],'--version'],stderr=sp.STDOUT,text=True),
                  hashes={str(p):digest(p) for p in (cfg,'endpoint.yaml','data/manifest.json',book,cmd[0])})
        save(folder/'metadata.json',meta)
        save(folder/'config.yaml',c)
        try:
            mlflow.log_params(c)
            with (folder/'server.log').open('wb') as log:
                proc=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
                try:
                    for _ in range(180):
                        if proc.poll() is not None:raise RuntimeError('Server exited')
                        try:
                            if requests.get(c['base_url'][:-3]+'/health',timeout=2).ok:break
                        except requests.RequestException:pass
                        time.sleep(1)
                    else:raise TimeoutError()
                    measure(folder,c,book.read_text(encoding='utf8'))
                finally:
                    proc.terminate()
                    proc.wait()
            stats=summarize(read(folder),c)
            save(folder/'metrics.json',stats)
            mlflow.log_metrics({f'{k}.{m}':v for k,d in stats.items() for m,v in d.items()})
            meta.update(status='completed')
        except BaseException:
            meta.update(status='failed',error=traceback.format_exc())
            raise
        finally:
            meta.update(end=now())
            save(folder/'metadata.json',meta)
            mlflow.log_artifacts(str(folder))

if __name__=='__main__':
    run(sys.argv[1])
