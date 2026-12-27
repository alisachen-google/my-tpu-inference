"""Client streaming P90 on matched long turns after balancing decode overlap.
Run from ubench-muse. Outputs aggregates only. Time after first token overlaps
both decode replicas, including network and buffering. This is descriptive.
"""
from pathlib import Path
from bisect import bisect_right
from collections import Counter,defaultdict
from statistics import mean
import json,sys

def read(name):
    events=Counter()
    d={}
    for line in Path('perreq',name+'.jsonl').open():
        item=json.loads(line)
        meta=item['metadata']
        if meta.get('was_cancelled') or meta.get('benchmark_phase')!='profiling':continue
        def get(k):return (item['metrics'].get(k) or {}).get('value') or 0
        s=meta['request_start_ns']+int(get('time_to_first_token')*1e6)
        t=meta['request_end_ns']
        if not get('time_to_first_token') or t<=s:continue
        events[s]+=1;events[t]-=1
        size=get('output_sequence_length')
        rate=get('output_token_throughput_per_user')
        if not rate and get('inter_token_latency')>0:rate=1000/get('inter_token_latency')
        if size>=1024 and rate:
            k=tuple(meta[z] for z in ('conversation_id','turn_index','source_trace_id','source_outer_idx','agent_depth'))
            assert k not in d
            d[k]=(size,s,t,rate)
    prev=min(events);active=area=0;totals={}
    for t in sorted(events):
        area+=(t-prev)*active
        active+=events[t]
        totals[t]=area;prev=t
    assert active==0
    return {k:(size,rate,(totals[t]-totals[s])/(t-s)) for k,(size,s,t,rate) in d.items()}

def pct(pairs):
    acc=0;bound=sum(y for x,y in pairs)*.1
    for x,y in sorted(pairs):
        acc+=y
        if acc>=bound:return round(x,2)

def analyze(a,b):
    x,y=read(a),read(b)
    ids=[k for k in x.keys()&y.keys() if x[k][0]==y[k][0]]
    groups=[defaultdict(list),defaultdict(list)]
    edges=(12,16,20,24,28,32)
    for i,d in enumerate([x,y]):
        for k in ids:
            size,rate,load=d[k]
            groups[i][bisect_right(edges,load)].append((rate,load))
    support={g for g in groups[0].keys()&groups[1].keys() if min(len(z[g]) for z in groups)>=10}
    print(a,b,'matched',len(ids),'load thresholds',edges)
    for n,z in zip([a,b],groups):
        raw=[(r,1) for g,v in z.items() for r,l in v]
        weights=[(r,len(groups[0][g])/len(z[g])) for g in support for r,l in z[g]]
        print(n,'load mean',round(mean(l for v in z.values() for r,l in v),2),
              'p90 empirical',pct(raw),'supported n',len(weights),'reweighted p90',pct(weights))
        print('bins',[(g,len(z[g]),pct([(r,1) for r,l in z[g]])) for g in sorted(z)])
if __name__=='__main__':analyze(*sys.argv[1:3])
