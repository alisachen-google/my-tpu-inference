import json,sys,collections,statistics as st
def pct(a,q):
    a=sorted(a); i=(len(a)-1)*q/100.0; lo=int(i); hi=min(lo+1,len(a)-1); return a[lo]+(a[hi]-a[lo])*(i-lo)
def run(p,ch=8):
    rows=[json.loads(l) for l in open(p)]
    ph=collections.Counter(r['metadata'].get('benchmark_phase') for r in rows)
    P=[r for r in rows if r['metadata'].get('benchmark_phase')!='warmup']
    R=[r for r in P if r.get('metrics') and not r.get('error')]
    m=lambda r,k:(r['metrics'].get(k) or {}).get('value')
    s=min(r['metadata']['request_start_ns'] for r in R); e=max(r['metadata']['request_end_ns'] for r in R)
    dur=(e-s)/1e9
    inp=sum(m(r,'input_sequence_length') or 0 for r in R); out=sum(m(r,'output_sequence_length') or 0 for r in R)
    hit=sum(m(r,'usage_prompt_cache_read_tokens') or 0 for r in R)/max(1,sum(m(r,'usage_prompt_tokens') or 0 for r in R))
    iv=[1000/m(r,'inter_token_latency') for r in R if m(r,'inter_token_latency')]
    tt=[m(r,'time_to_first_token') for r in R if m(r,'time_to_first_token') is not None]
    print(p,dict(ph),'ok=%d err=%d dur=%.0f tok/s/chip=%.0f out/s=%.0f intv p90=%.1f p50=%.1f ttft mean=%.1f p90=%.1f hit=%.3f'%(len(R),len(P)-len(R),dur,(inp+out)/dur/ch,out/dur,pct(iv,10),pct(iv,50),st.mean(tt)/1e3,pct(tt,90)/1e3,hit))
for p in sys.argv[1:]: run(p)
