from pathlib import Path
import re,base64
from replay import collect
from summary import summarize
runs=collect()
def pts(s):
    return [v for k,v in runs[s][2].items() if k.isdigit()]
def rows(s):
    return [r for r in runs[s][1] if not r['warm']]
def f(x,n=2):
    return f'{x:.{n}f}'.replace('.',',')
def col(key,scale=1000):
    return ' & '.join(f(r[key]/scale) for r in pts('input'))
def table(lines):
    return '\n'.join(' & '.join(line)+r'\\' for line in lines)
def fill(src,values):
    return re.sub('@([a-z0-9]+)@',lambda m:str(values[m[1]]),src)
def read(p):
    return Path(p).read_text(encoding='utf8')
def write(p,s):
    Path(p).write_text(s,encoding='utf8')
for name in runs:
    assert all(r['status']=='ok' for r in runs[name][1])
    log=read('logs/'+(name if name in ['load','half','cache'] else 'input')+'.txt')
    cfg=runs[name][0]
    assert f"n_ctx_slot = {cfg['context']//cfg['slots']}," in log
    assert float(re.search(r'CPU KV buffer size =\s*([\d.]+)',log)[1])==cfg['context']*144/1024
assert runs['check'][2]['repeat']['equal']==1
i,o,l,h=map(pts,('input','output','load','half'))
assert all(d['hits']==0 for d in l+h)
for s in ('load','half'):
    c,rs,_,_=runs[s]
    assert [d['passed'] for d in summarize(rs,dict(c,ttft_limit_ms=15000)).values()]==[1,0,0]
r=next(q for q in rows('output') if q['y']==64)
ex=next(q for q in rows('load') if q['id']=='load-2-00')
span=r['tN']-r['t1']
fit=runs['output'][2]['fit']
a,b=fit['intercept'],fit['slope']
gb=2497280736/1e9
times=' / '.join(f(q['ttft']/1000,3) for q in rows('cache'))
boost=f(runs['cache'][2]['repeat']['speedup'],1)
log=read('runs/'+runs['cache'][3]['run_id']+'/server.log')
counts=re.findall(r'prompt eval time = .*?ms /\s+(\d+) tokens',log)[1:]
assert counts[1:]==['1','1']
proof=f'После прогрева сервер обработал {counts[0]} токенов входа при первом вызове и по одному при повторах.'
effect=f"При переходе от одного клиента к четырём скорость выросла с {f(l[0]['tok_s'])} до {f(l[2]['tok_s'])} токена/с, а p90 TTFT с {f(l[0]['p90']/1000)} до {f(l[2]['p90']/1000)} с."
boundary='Ни один уровень не прошёл исходные пределы. Прогноз для одного клиента оказался оптимистичным.'
scenario='Если после опыта ослабить порог TTFT до 15 с, в обоих профилях проходит один клиент из проверенных уровней.'
halftext=f"При четырёх клиентах p90 изменился с {f(l[2]['p90']/1000)} до {f(h[2]['p90']/1000)} с. Допуск остался прежним."
ratio=f(i[-1]['ttft']/i[-2]['ttft'])
values=dict(gb=f(gb,3),floor=f(1000*gb/51.2,1),tt=col('ttft'),tmin=col('ttft_min'),tmax=col('ttft_max'),speed=col('prefill',1),
 ratio=ratio,first=f(i[0]['prefill']),last=f(i[-1]['prefill']),cache=times,boost=boost,proof=proof,
 outrows=table([[str(d['y']),f(d['ttft']/1000),f(d['tpot']),f(d['total']),f(d['total_min'])+'--'+f(d['total_max'])] for d in o]),
 sample=r['id'],span=f(span,4),tokens=r['pout'],spandot=f(span,4).replace(',','{,}'),gaps=r['pout']-1,tpot=f(r['tpot']),
 a=f(a).replace(',','{,}'),b=f(b,4).replace(',','{,}'),intercept=f(a),slope=f(b*1000),ttlow=f(min(d['ttft'] for d in o)/1000),tthigh=f(max(d['ttft'] for d in o)/1000),
 loadrows=table([[str(runs[s][0]['context']),str(d['clients']),f(d['tok_s']),f(d['rps'],4),f(d['ttft']/1000),f(d['p90']/1000),f(d['tpot']),f(d['goodput'],3)] for s in ('load','half') for d in pts(s)]),
 loadtext=boundary,exampleload=f"В {ex['id']} первый текст появился через {f(ex['ttft']/1000)} с, TPOT составил {f(ex['tpot'])} мс.",
 compare=effect,halftext=halftext,next=scenario+' В ЛР2 стоит ограничивать объём найденных документов. В ЛР4–ЛР8 полезно повторно использовать общий префикс и планировать долгие серии заранее.')
write('main.tex',read('title.tex')+'\n'+fill(read('body.tex'),values))
if Path('build/guide.tmp').exists():
    guide=dict(story=effect+' '+boundary,input=f"Медиана TTFT на 128 токенах равна {f(i[0]['ttft']/1000)} с, на 2048 уже {f(i[3]['ttft']/1000)} с, на 4096 достигает {f(i[4]['ttft']/1000)} с. Последнее удвоение дало рост в {ratio} раза.",
     fit=f"Получилось T = {f(a)} + {f(b,4)} × (N − 1) секунд. Медиана TPOT для 16 токенов равна {f(o[0]['tpot'])} мс, для 1024 токенов — {f(o[-1]['tpot'])} мс. Это слабее изменения полного времени, но разница есть.",
     example=f"{r['id']} · вход 1024, выход 64\nt0 = {r['t0']:.6f} с\nt1 = {r['t1']:.6f} с\ntN = {r['tN']:.6f} с\nTTFT = t1 − t0 = {f(r['ttft']/1000,3)} с\nTPOT = {f(span,6)} / 63 × 1000 = {f(r['tpot'],3)} мс\nВсего = TTFT + 63 × TPOT = {f(r['total'],3)} с (после перевода в секунды)",
     load=effect+' '+boundary,table='<table><tr><th>Клиенты</th><th>Ток./с</th><th>p90 TTFT, с</th><th>TPOT, мс</th><th>Успели</th></tr>'+''.join(f"<tr><td>{d['clients']}</td><td>{f(d['tok_s'])}</td><td>{f(d['p90']/1000)}</td><td>{f(d['tpot'])}</td><td>{d['hits']}/16</td></tr>" for d in l)+'</table>',
     cache=f"На трёх одинаковых запросах TTFT в секундах составил {times}. Ускорение второго вызова в {boost} раза. {proof} Это выигрыш до первого текста, не ускорение всего ответа в той же пропорции.",
     equal='В проверке check оба текста из 64 токенов совпали. Два совпадения не гарантируют одинаковый результат всегда.',
     half='Прогноз был таким: память уменьшится вдвое, граница останется прежней. Подробные журналы подтвердили 2304 и 1152 МиБ. '+halftext,
     demo=scenario+' В исходной конфигурации для c = 1 вместо 0/16 теперь проходят 16/16. Столбец pass меняется с 0 на 1.',rid=runs['output'][3]['run_id'],id=r['id'])
    for n,s in enumerate(['input','output','load'],1):
        guide['fig'+str(n)]='<img alt="'+s+'" src="data:image/png;base64,'+base64.b64encode(Path('figures/'+s+'.png').read_bytes()).decode()+'">'
    template=read('build/guide.tmp').replace('--limit 2','--limit 15').replace('Ужесточу требование к первому токену до двух секунд','Ослаблю требование к первому токену до 15 секунд').replace('только уменьшиться','только увеличиться')
    write('../ЛР1 — подготовка к защите.html',fill(template,guide))
