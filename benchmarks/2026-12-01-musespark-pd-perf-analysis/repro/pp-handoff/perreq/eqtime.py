"""eqtime.py <minutes,..> <name>:<chips> ...: runs compared over the same elapsed time of their own timed phase."""
import json,sys,statistics as st
T=[float(x) for x in sys.argv[1].split(',')]; v=lambda d,k:(lambda x:x.get('value') if isinstance(x,dict) else x)(d['metrics'].get(k))
R={}
for a in sys.argv[2:]:
    n,c=a.split(':'); ph=[]
    for l in open(f'perreq/{n}.jsonl'):
        try: d=json.loads(l)
        except Exception: continue
        if d['metadata'].get('benchmark_phase')=='profiling' and isinstance(v(d,'time_to_first_token'),(int,float)): ph.append(d)
    t0=min(d['metadata']['request_start_ns'] for d in ph)/1e9; R[n]=(int(c),t0,ph,max(d['metadata']['request_end_ns'] for d in ph)/1e9-t0)
print('| Run | Minutes | Requests per chip-second | tok/s per chip | Input a request | Interactivity p90 / p50 | TTFT mean (s) |')
for t in T:
    for n,(c,t0,ph,span) in R.items():
        if span<t*60-30: print(f'| {n} | {t:g} | only {span/60:.1f} min so far |'); continue
        x=[d for d in ph if d['metadata']['request_end_ns']/1e9-t0<=t*60]; tok=sum((v(d,'input_sequence_length') or 0)+(v(d,'output_sequence_length') or 0) for d in x)
        it=sorted(1000/v(d,'inter_token_latency') for d in x if v(d,'inter_token_latency'))
        print(f"| {n} | {t:g} | {len(x)/t/60/c:.4f} | {tok/t/60/c:,.0f} | {st.mean(v(d,'input_sequence_length') or 0 for d in x)/1e3:.1f}K | {it[int(.1*len(it))]:.1f} / {st.median(it):.1f} | {st.mean(v(d,'time_to_first_token') for d in x)/1e3:.1f} |")
