"""Client timing and cached-token coverage as a function of prompt length. Never log identifiers."""
import sys,json,statistics as st
from pathlib import Path
import streamcheck
from common_inputs import load
def cache(name):
    out={}
    with Path('perreq',name+'.jsonl').open() as f:
        for line in f:
            o=json.loads(line)
            d,m=o['metadata'],o['metrics']
            if d['benchmark_phase']!='profiling' or d.get('was_cancelled'):continue
            k=tuple(d[z] for z in ('conversation_id','turn_index','source_trace_id','source_outer_idx','agent_depth'))
            out[k]=(m.get('usage_prompt_cache_read_tokens') or {}).get('value')
    return out
def pair(x,y):
    a,b=[load(n)[0] for n in (x,y)]
    t,u=map(streamcheck.load,(x,y))
    c,e=map(cache,(x,y))
    print('matched by source and output length, groups by reference input')
    print('upper, common, #reference-only, #candidate-only, extra input delta (millions), TTFT mean/p90 s, stream mean s, P90 tok/s, uncached mean tokens, reference then candidate')
    for lo,hi in ((0,64000),(64000,128000),(128000,256000),(256000,400000),(400000,99999999)):
        keys=[k for k in t.keys()&u.keys() if lo<=a[k][0]<hi and t[k].length==u[k].length]
        more=[[d[k][0] for k in d.keys()-other.keys() if lo<=d[k][0]<hi]for d,other in ((a,b),(b,a))]
        if not keys:continue
        def stats(turn,d,ca):
            tt=[turn[i].first_ms/1e3 for i in keys]
            rates=[turn[i].rate for i in keys if turn[i].rate]
            new=[d[i][0]-ca[i]for i in keys if ca[i]!=None]
            return [round(st.mean(tt),2),round(streamcheck.percentile(tt,90),2),round(st.mean(turn[i].stream_ms for i in keys)/1000,2),streamcheck.percentile(rates,10) if rates else None,round(st.mean(new)) if new else None]
        print(hi,len(keys),*[len(v)for v in more],round((sum(more[1])-sum(more[0]))/1e6,2),stats(t,a,c),stats(u,b,e))
if __name__=='__main__':pair(*sys.argv[1:])
