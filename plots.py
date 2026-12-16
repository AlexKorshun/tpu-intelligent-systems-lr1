"""Rebuild figures and print tables from the saved MLflow experiment."""
import base64,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
from replay import collect
from summary import summarize

def points(stats):
    return [v for k,v in stats.items() if k.isdigit()]

def finish(fig,ax,xlabel,ylabel,name,run):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y',alpha=.25)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    for ext in ['png','pdf']:
        p=Path('figures',name+'.'+ext)
        fig.savefig(p,dpi=180,bbox_inches='tight',pad_inches=.05)
        mlflow.log_artifact(str(p),'figures',run_id=run)
    plt.close(fig)

def draw(runs):
    mlflow.set_tracking_uri('sqlite:///mlflow.db')
    df=mlflow.search_runs(experiment_names=['lr1'])
    df.to_csv('mlflow_runs.csv',index=False)
    Path('figures').mkdir(exist_ok=True)
    for s,(cfg,rows,stats,meta) in runs.items():
        rid=meta['run_id']
        record=df[df.run_id==rid].iloc[0]
        for k,d in stats.items():
            for field,value in d.items():
                assert abs(record['metrics.'+k+'.'+field]-value)<1e-6
        if s not in ['input','output','load']:continue
        data=points(stats)
        fig,ax=plt.subplots(figsize=(7.1,2.2),layout='constrained')
        ink='#006d70'
        if s=='input':
            x=[d['x'] for d in data]
            y=[d['ttft']/1000 for d in data]
            ax.errorbar(x,y,yerr=[[abs(d['ttft']-d['ttft_'+suffix])/1000 for d in data] for suffix in ['min','max']],color=ink,marker='o',capsize=5)
            ax.set_xticks(x)
            finish(fig,ax,'Вход, токены','TTFT, с',s,rid)
        elif s=='output':
            a,b=stats['fit']['intercept'],stats['fit']['slope']
            ax.plot([1,1024],[a,a+b*1023],color='#c26622',label='Линейная модель')
            for d in data:
                ax.scatter([d['y']]*5,[r['total'] for r in rows if not r['warm'] and r['y']==d['y']],s=14,color=ink,alpha=.5)
            ax.scatter([d['y'] for d in data],[d['total'] for d in data],marker='D',s=30,color=ink,label='Медианы',zorder=4)
            ax.legend(frameon=False)
            ax.set_xticks([16,64,256,512,768,1024])
            finish(fig,ax,'Выход, токены','Полное время, с',s,rid)
        else:
            for series,label,color in [('load','16 384',ink),('half','8192','#c26622')]:
                levels=points(runs[series][2])
                ax.plot([d['tok_s'] for d in levels],[d['p90']/1000 for d in levels],marker='o',color=color,label=label)
                if series=='load':
                    for d in levels:
                        ax.annotate('c='+str(d['clients']),(d['tok_s'],d['p90']/1000),xytext=(-29,4),textcoords='offset points',color=color)
            ax.axhline(cfg['ttft_limit_ms']/1000,color='#687b8f',ls='--',lw=1)
            ax.legend(frameon=False,loc='upper left',title='Контекст')
            ax.margins(y=.18)
            finish(fig,ax,'Суммарная скорость, токены/с','p90 TTFT, с',s,rid)

if __name__=='__main__':draw(collect())
