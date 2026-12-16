"""Streaming adapter and prompt builder for llama-server."""
from time import perf_counter as clock
import requests
from openai import OpenAI

def metrics(t0,t1,tN,n):
    if n<2 or not t0<=t1<=tN:
        raise ValueError("Invalid timeline")
    return dict(ttft=1000*(t1-t0),tpot=1000*(tN-t1)/(n-1),total=tN-t0)

class Meter:
    def __init__(self,c,book):
        self.c=c
        self.api=OpenAI(base_url=c['base_url'],api_key='none',max_retries=0,timeout=600)
        self.root=c['base_url'].removesuffix('/v1')
        self.tokens=self.encode(book[book.index('It is a truth universally acknowledged'):][:150000])
        assert len(self.tokens)>26000

    def post(self,path,**args):
        r=requests.post(self.root+'/'+path,json=args,timeout=60)
        r.raise_for_status()
        return r.json()

    def encode(self,text):
        return self.post('tokenize',content=text,add_special=False,parse_special=True)['tokens']

    def build(self,label,length,offset):
        prefix=f'{label} Summarize the following text in one sentence.\n'
        count=length-24
        for _ in range(10):
            excerpt=self.post('detokenize',tokens=self.tokens[offset:offset+count])['content']
            messages=[dict(role='user',content=prefix+excerpt)]
            prompt=self.post('apply-template',messages=messages)['prompt']
            delta=length-len(self.encode(prompt))
            if delta==0:
                return messages
            count+=delta
        raise ValueError((label,length,count))

    def timed_chat(self,messages,n,**params):
        cfg=self.c
        args=dict(cfg['generation'],max_tokens=n,**params)
        chunks=[]
        times=[]
        usage=None
        reason=None
        row=dict(status='error',error=None,text='',times=times,finish=None)
        t0=clock()
        try:
            stream=self.api.chat.completions.create(model=cfg['model'],messages=messages,
                stream=True,stream_options={'include_usage':True},
                extra_body=dict(ignore_eos=True,cache_prompt=cfg['cache']),**args)
            for event in stream:
                stamp=clock()
                if event.usage:
                    usage=event.usage
                if event.choices:
                    choice=event.choices[0]
                    reason=choice.finish_reason or reason
                    if choice.delta.content:
                        times.append(stamp)
                        chunks.append(choice.delta.content)
            if not usage or not times:
                raise ValueError('Missing usage or content')
            row.update(pin=usage.prompt_tokens,pout=usage.completion_tokens,
                       t1=times[0],tN=times[-1],**metrics(t0,times[0],times[-1],usage.completion_tokens))
            if row['pout']!=n:
                raise ValueError('Wrong completion length')
            row['status']='ok'
        except Exception as e:
            row['error']=repr(e)
        row.update(end=clock(),t0=t0,finish=reason,text=''.join(chunks))
        return row
