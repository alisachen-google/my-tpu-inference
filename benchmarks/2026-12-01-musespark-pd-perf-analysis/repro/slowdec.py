"""slowdec.py <profile_export.jsonl> <out.json>: per-request decode records of the timed phase (first token, end, prompt, output, ITL) and the percentiles of per-request speed; p10 of that speed is the benchmark's p90 interactivity."""
import json,sys,statistics as st,bisect
R=[]
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except Exception: continue
    md=r['metadata']; me=r['metrics']
    if md.get('benchmark_phase')!='profiling' or r.get('error'): continue
    g=lambda k: (me.get(k) or {}).get('value')
    osl=g('output_sequence_length'); ttft=g('time_to_first_token'); lat=g('request_latency'); isl=g('input_sequence_length')
    if not osl or osl<2 or ttft is None: continue
    sp=g('output_token_throughput_per_user'); itl=g('inter_token_latency')
    dec=(lat-ttft)/1000.0
    R.append(dict(s=md['request_start_ns']/1e9, ft=md['request_start_ns']/1e9+ttft/1000, e=md['request_end_ns']/1e9, isl=isl, osl=osl, ttft=ttft/1000, sp=sp, itl=itl, mine=(osl-1)/dec if dec>0 else None, depth=md.get('agent_depth',0), turn=md.get('turn_index')))
print('requests with 2+ output tokens:',len(R), 'keys present:', sum(1 for r in R if r['sp'] is not None), sum(1 for r in R if r['itl'] is not None))
def pct(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
sp=[r['sp'] for r in R if r['sp']]; print('output_token_throughput_per_user p10/p50/p90: %.1f / %.1f / %.1f'%(pct(sp,.1),pct(sp,.5),pct(sp,.9)))
itl=[r['itl'] for r in R if r['itl']]; 
if itl: print('1000/ITL at ITL p90/p50: %.1f / %.1f'%(1000/pct(itl,.9),1000/pct(itl,.5)))
json.dump(R,open(sys.argv[2],'w'))
