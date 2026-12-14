"""mixload.py <profile_export.jsonl> <label>: requests per s, share of tokens, TTFT and speed by prompt size class in the timed phase."""
import json,sys,collections
def pct(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))] if v else 0
name=sys.argv[2]; R=[]
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except Exception: continue
    md=r['metadata']; me=r['metrics']
    if md.get('benchmark_phase')!='profiling' or r.get('error'): continue
    g=lambda k:(me.get(k) or {}).get('value')
    isl=g('input_sequence_length'); 
    if isl is None: continue
    R.append((isl, (g('time_to_first_token') or 0)/1000, g('output_sequence_length') or 0, md.get('root_correlation_id') or md.get('x_correlation_id'), md['request_start_ns']/1e9, md['request_end_ns']/1e9, g('inter_token_latency')))
dur=max(r[5] for r in R)-min(r[4] for r in R); tot=sum(r[0] for r in R)
print('%s: %d requests, %.3f req/s, %.0fK input per request, %.0fK input tok/s, lanes(roots) seen %d'%(name,len(R),len(R)/dur,tot/len(R)/1e3,tot/dur/1e3,len(set(r[3] for r in R))))
for lo,hi,lab in ((300000,10**9,'300K+'),(100000,300000,'100-300K'),(30000,100000,'30-100K'),(0,30000,'<30K')):
    S=[r for r in R if lo<=r[0]<hi]
    if not S: continue
    itl=[r[6] for r in S if r[6]]
    print('  %-9s %5d req (%4.1f%%)  %5.1f%% of tokens  %.3f req/s  TTFT mean %5.1f s p90 %5.1f  out %4.0f  speed p50 %.0f'%(lab,len(S),100*len(S)/len(R),100*sum(r[0] for r in S)/tot,len(S)/dur,sum(r[1] for r in S)/len(S),pct([r[1] for r in S],.9),sum(r[2] for r in S)/len(S),1000/pct(itl,.5) if itl else 0))
