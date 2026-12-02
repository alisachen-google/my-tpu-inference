import json,sys,re,statistics as st,datetime as dt,collections
D=sys.argv[1]
recs=[json.loads(l) for l in open(D+'/profile_export.jsonl')]
print('phases',collections.Counter(r['metadata']['benchmark_phase'] for r in recs))
P=[r for r in recs if r['metadata']['benchmark_phase']=='profiling' and 'metrics' in r and 'time_to_first_token' in r.get('metrics',{})]
keys=collections.Counter(k for r in P for k in r['metrics']); print([k for k in keys if 'cache' in k or 'reason' in k or 'inter' in k or 'think' in k])
def v(r,k): return r['metrics'][k]['value'] if k in r['metrics'] else None
t0=min(r['metadata']['request_start_ns'] for r in P); t1=max(r['metadata']['request_end_ns'] for r in P); W=(t1-t0)/1e9
print('n',len(P),'window_s',round(W,1), dt.datetime.utcfromtimestamp(t0/1e9), dt.datetime.utcfromtimestamp(t1/1e9))
def q(xs,p): xs=sorted(xs); return xs[min(len(xs)-1,int(p*len(xs)))]
def desc(name,xs): xs=[x for x in xs if x is not None]; print(f'{name:34s} n={len(xs)} mean={st.mean(xs):.1f} p10={q(xs,.1):.1f} p50={q(xs,.5):.1f} p90={q(xs,.9):.1f} p99={q(xs,.99):.1f} sum={sum(xs):.0f}')
inp=[v(r,'input_sequence_length') for r in P]; out=[v(r,'output_sequence_length') for r in P]
desc('input_tokens',inp); desc('output_tokens',out)
for k in ['time_to_first_token','request_latency','decode_duration','full_decode_duration','inter_token_latency','usage_prompt_tokens_cached','usage_cached_tokens','prefill_throughput_per_user','output_token_throughput_per_user']:
    if keys.get(k): desc(k,[v(r,k) for r in P])
ck=[k for k in keys if 'cach' in k]; print('cache keys',ck)
for k in ck: desc(k,[v(r,k) for r in P])
ttft=sum(v(r,'time_to_first_token') for r in P)/1e3; lat=sum(v(r,'request_latency') for r in P)/1e3
print('lane-seconds: total=%.0f (32 lanes x W=%.0f) ttft=%.0f (%.1f%%) decode=%.0f (%.1f%%) idle/think=%.0f (%.1f%%)'%(32*W,32*W,ttft,100*ttft/(32*W),lat-ttft,100*(lat-ttft)/(32*W),32*W-lat,100*(32*W-lat)/(32*W)))
print('req/s',len(P)/W,'tok/s/chip',(sum(inp)+sum(out))/W/4,'out tok/s',sum(out)/W)
# interactivity per request = 1000/tpot
tp=[ (v(r,'request_latency')-v(r,'time_to_first_token'))/(v(r,'output_sequence_length')-1) for r in P if v(r,'output_sequence_length')>1]
desc('tpot_ms',tp); print('p90 interactivity', 1000/q(tp,.9), 'median',1000/q(tp,.5))
# concurrency in flight over time (decode-phase and prefill-phase counts)
ev=[]
for r in P:
    s=r['metadata']['request_start_ns']/1e9; f=s+v(r,'time_to_first_token')/1e3; e=s+v(r,'request_latency')/1e3
    ev+= [(s,'w',1),(f,'w',-1),(f,'d',1),(e,'d',-1)]
ev.sort(); cur={'w':0,'d':0}; last=ev[0][0]; acc=collections.defaultdict(float); accd=collections.defaultdict(float)
for t,k,dv in ev:
    acc[cur['w']]+=t-last; accd[cur['d']]+=t-last; last=t; cur[k]+=dv
T=sum(acc.values())
print('time-avg waiting-for-first-token=%.2f decoding=%.2f'%(sum(k*x for k,x in acc.items())/T,sum(k*x for k,x in accd.items())/T))
print('decoding count dist (frac time):',{k:round(x/T,3) for k,x in sorted(accd.items())})
print('waiting count dist:',{k:round(x/T,3) for k,x in sorted(acc.items())})
json.dump({'t0':t0/1e9,'t1':t1/1e9},open(D+'/window.json','w'))
