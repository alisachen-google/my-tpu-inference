"""Four simultaneous, paired AgentX runs. Usage from the benchmark directory:
python3 perreq/frontier_four.py SP1 PP1 SP2 PP2 SP3 PP3 SP4 PP4
Check manifests, clock, cluster, diagnostics and artifacts separately first.
These are four runs of the same workload, not a sample of new workloads.
"""
import datetime as dt
import json
import math
from pathlib import Path
import statistics as st
import sys

import streamcheck


def load(name):
    s=json.loads(Path('stall',name+'.digest.json').read_text())
    assert s['name']==name and s['output_error']==0 and s['good']==s['profiled']>0
    assert 899<=s['secs']<=1150
    s['start']=dt.datetime.fromisoformat(s['time'])
    return s


def compare(names):
    assert len(names)==len(set(names))==8
    arms=list(map(load,names))
    start=[d['start'] for d in arms]
    spread=(max(start)-min(start)).total_seconds()
    assert spread<3600,spread
    print('Clock spread s',spread,'shared time across 900 s phases',max(0,900-spread))
    print('Pair order is baseline then candidate. P90_long uses matched >=1024 token outputs.')
    for i in range(0,8,2):
        a,b=arms[i:i+2]
        offset=(b['start']-a['start']).total_seconds()
        print('Pair',i//2+1,'start difference s',offset,'overlap s',max(0,900-abs(offset)))
        turns=[streamcheck.load(d['name']) for d in (a,b)]
        common=set(turns[0])&set(turns[1])
        same=[k for k in common if turns[0][k].length==turns[1][k].length]
        keys=[k for k in same if all(t[k].length>=1024 and t[k].rate>0 for t in turns)]
        print('Matched, equal output length, both long with valid rates',len(common),len(same),len(keys))
        for d,t in zip((a,b),turns):
            assert len(t)==d['good']
            d['P90_long']=streamcheck.percentile([t[k].rate for k in keys],10)
            print(d['name'],d['time'],*[d[m] for m in ['good','secs','rps','tpc','p90','ttft','hit','isl','osl','otps','P90_long']])
    print('Metric | baseline | candidate | paired % changes | mean % | SE pp | approximate t interval, 95% | range')
    for k in ['tpc','p90','rps','ttft','ttft90','hit','isl','osl','otps','P90_long']:
        x,y=([a[k] for a in arms[j::2]] for j in (0,1))
        pct=[100*(b/a-1) for a,b in zip(x,y)]
        se=st.stdev(pct)/math.sqrt(len(pct))
        m=st.fmean(pct)
        width=3.182446305*se
        print(f"{k} | {st.fmean(x):.2f} | {st.fmean(y):.2f} | "+', '.join(f'{v:+.2f}' for v in pct)+
              f" | {m:+.2f} | {se:.2f} | {m-width:+.2f} to {m+width:+.2f} | {min(pct):+.2f} to {max(pct):+.2f}")
    print('Student t interval with 3 degrees of freedom, assuming independent pair differences. Cluster effects can be shared.')


if __name__=='__main__':
    compare(sys.argv[1:])
