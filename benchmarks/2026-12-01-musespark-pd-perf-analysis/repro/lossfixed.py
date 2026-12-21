"""lossfixed.py <name> ...: losses (tokens of earlier turns computed again) over 4K tokens, split by whether the same turn of
the same trace loses about the same amount in every run that reaches it (fixed by the data: the history was rewritten or
the turn forks from an old position) or only in some runs (evicted there)."""
import sys,json,collections
sys.path.insert(0,'perreq'); from reusepat import v
def ev(n):
    best={}; o={}; al=set(); rows=[]
    for l in open(f'perreq/{n}.jsonl'):
        try: d=json.loads(l)
        except Exception: continue
        if v(d,'usage_prompt_tokens'): rows.append(d)
    rows.sort(key=lambda d:d['metadata']['request_start_ns'])
    for d in rows:
        m=d['metadata']; L=int(v(d,'usage_prompt_tokens')); h=int(v(d,'usage_prompt_cache_read_tokens') or 0); c=(m['x_correlation_id'],m['conversation_id']); p=min(best.get(c,0),L)
        k=(m['conversation_id'],m['turn_index'])
        if c in best and m['benchmark_phase']=='profiling': al.add(k); (o.__setitem__(k,p-h) if p-h>4096 else None)
        best[c]=max(best.get(c,0),L)
    return o,al
N=sys.argv[1:]; E={n:ev(n) for n in N}
for n in N:
    o,al=E[n]; f=e=u=0; fc=ec=0
    for k,x in o.items():
        oth=[m for m in N if m!=n and k in E[m][1]]
        if len(oth)<2: u+=x; continue
        same=sum(1 for m in oth if abs(E[m][0].get(k,0)-x)<max(4096,.1*x))
        if same>=.75*len(oth): f+=x;fc+=1
        else: e+=x;ec+=1
    print(f'{n}: fixed by the data {f/1e6:.2f}M ({fc}) | only in some runs, so evicted {e/1e6:.2f}M ({ec}) | seen in too few runs {u/1e6:.2f}M')
