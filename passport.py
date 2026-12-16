"""Capture detailed startup allocations without running inference."""
from run import *
import re
Path('logs').mkdir(exist_ok=True)
for series in ['input','cache','load','half']:
    c={**yaml.safe_load(Path('endpoint.yaml').read_text()),**yaml.safe_load(Path('configs',series+'.yaml').read_text())}
    path=Path('logs',series+'.txt')
    cmd=command(c)+['-lv','4']
    with path.open('wb') as log:
        log.write((sp.list2cmdline(cmd)+'\n').encode())
        log.flush()
        process=sp.Popen(cmd,stdout=log,stderr=sp.STDOUT)
        try:
            for _ in range(120):
                if process.poll() is not None:raise RuntimeError('exit')
                if 'listening on' in path.read_text(errors='replace'):break
                time.sleep(.5)
            else:raise TimeoutError()
        finally:
            process.terminate()
            process.wait()
