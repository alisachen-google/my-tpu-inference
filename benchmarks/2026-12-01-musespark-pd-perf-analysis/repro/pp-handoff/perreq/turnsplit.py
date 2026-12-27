"""turnsplit.py <a.jsonl> <b.jsonl>: closed-loop split of a run into where its requests are. By Little's law the mean
number of requests in a state is (requests/s x mean seconds in it), so the states add up to the requests in flight, and
two runs can be compared state by state. Profiling-phase requests only; b is compared with a."""
import json,sys,statistics as st
def load(f):
    R=[]
    for l in open(f):
        r=json.loads(l); m=r['metadata']
        if m['benchmark_phase']!='profiling' or m['was_cancelled']: continue
        x=r['metrics']; g=lambda k,d=0.0:(x.get(k) or {}).get('value',d)
        R.append(dict(s=m['request_start_ns']/1e9,e=m['request_end_ns']/1e9,conv=m['conversation_id'],root=m['root_correlation_id'],depth=m['agent_depth'],
                      ttft=g('time_to_first_token')/1e3,lat=g('request_latency')/1e3,isl=g('input_sequence_length'),osl=g('output_sequence_length'),hit=g('usage_prompt_cache_read_tokens')))
    return R
def sm(R):
    A=min(r['s'] for r in R); B=max(r['s'] for r in R); T=B-A; n=len(R); lam=n/T
    roots={}
    for r in R: roots.setdefault(r['root'],[]).append((r['s'],r['e']))
    # share of a session's span with at least one request in flight
    busy=0.0
    for v in roots.values():
        v.sort(); cs,ce=v[0]
        for s,e in v[1:]:
            if s>ce: busy+=ce-cs; cs,ce=s,e
            else: ce=max(ce,e)
        busy+=ce-cs
    return dict(n=n,T=T,lam=lam,ttft=st.mean(r['ttft'] for r in R),dec=st.mean(r['lat']-r['ttft'] for r in R),lat=st.mean(r['lat'] for r in R),isl=st.mean(r['isl'] for r in R),osl=st.mean(r['osl'] for r in R),
                new=st.mean(r['isl']-r['hit'] for r in R),sessions=len(roots),busy=busy/T,sub=sum(r['depth']>0 for r in R)/n)
X=[sm(load(f)) for f in sys.argv[1:3]]
print('| | '+' | '.join(f.split('/')[-1].split('.')[0] for f in sys.argv[1:3])+' | change |\n|---|---|---|---|')
for k,name,f in (('lam','requests/s','%.3f'),('ttft','mean TTFT, s','%.2f'),('dec','mean decode, s','%.2f'),('lat','mean request, s','%.2f'),('isl','prompt tokens','%.0f'),('new','uncached prompt tokens','%.0f'),('osl','output tokens','%.0f'),('sub','sub-agent share','%.2f'),('sessions','sessions seen','%d'),('busy','sessions with a request in flight, mean','%.1f')):
    a,b=X[0][k],X[1][k]; print(f'| {name} | {f%a} | {f%b} | {100*(b/a-1):+.1f}% |')
for k,name in (('ttft','requests waiting for a first token, mean'),('dec','requests decoding, mean')):
    a,b=[x['lam']*x[k] for x in X]; print(f'| {name} | {a:.1f} | {b:.1f} | {b-a:+.1f} |')
