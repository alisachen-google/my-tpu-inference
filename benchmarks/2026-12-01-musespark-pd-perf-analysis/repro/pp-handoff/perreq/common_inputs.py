"""Separate the request rate and mean token count in AgentX totals. Emit aggregates only."""
import json,sys,statistics as st
from pathlib import Path

def load(n):
    rows={}
    with Path('perreq',n+'.jsonl').open() as src:
        for line in src:
            obj=json.loads(line)
            d,m=obj['metadata'],obj['metrics']
            if d['benchmark_phase']!='profiling' or d.get('was_cancelled'):continue
            k=tuple(d[z] for z in ('conversation_id','turn_index','source_trace_id','source_outer_idx','agent_depth'))
            assert k not in rows
            rows[k]=tuple(m[z]['value'] for z in ('input_sequence_length','output_sequence_length'))
    info=json.loads(Path('stall',n+'.summary.json').read_text())
    w=info['request_metrics']['throughput']['duration_seconds']
    total=sum(a+b for a,b in rows.values())
    assert len(rows)==info['num_requests_successful']
    assert abs(total/w-info['request_metrics']['throughput']['total']['tokens_per_second'])<.1
    return rows,w,total

def summarize(x,y):
    a,b=map(load,(x,y))
    k=a[0].keys()&b[0].keys()
    print('Common',len(k),'same input length',sum(a[0][i][0]==b[0][i][0] for i in k),'same output length',sum(a[0][i][1]==b[0][i][1] for i in k))
    for n,(d,w,t) in zip([x,y],[a,b]):
        common=[d[i][0] for i in k]
        extra=[d[i][0] for i in d.keys()-k]
        print(n,'common mean input',round(st.mean(common),2),'others',len(extra),'mean input',round(st.mean(extra),2) if extra else None,'per request tokens',round(t/len(d),2))
    r=(len(b[0])/b[1])/(len(a[0])/a[1])
    s=(b[2]/len(b[0]))/(a[2]/len(a[0]))
    print('percent change rps, tokens/turn, total',*[round(100*(v-1),3) for v in (r,s,r*s)])
if __name__=='__main__':summarize(*sys.argv[1:])
