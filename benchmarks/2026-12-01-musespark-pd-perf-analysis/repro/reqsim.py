import json,sys,statistics as st
rows=[]
keys=set()
for l in open(sys.argv[1]):
    d=json.loads(l); m=d['metadata']; x=d['metrics']
    if m.get('benchmark_phase')!='profiling': 
        keys.add(m.get('benchmark_phase')); continue
    g=lambda k:(x.get(k) or {}).get('value')
    rows.append((m['request_start_ns']/1e9, g('usage_prompt_tokens') or g('input_sequence_length') or 0, g('usage_prompt_cache_read_tokens') or g('usage_cached_tokens'), g('time_to_first_token')))
    if len(rows)==1: print(sorted(k for k in x if 'usage' in k or 'cache' in k or 'input' in k))
print('other phases',keys,'n',len(rows))
rows.sort()
ctx=[r[1]/1000 for r in rows]
q=lambda p:sorted(ctx)[int(p*(len(ctx)-1))]
print('ctx K: mean %.1f p10 %.1f p50 %.1f p90 %.1f max %.1f'%(st.mean(ctx),q(.1),q(.5),q(.9),max(ctx)))
c=[r[2] for r in rows if r[2] is not None]
if c:
    un=[(r[1]-r[2]) for r in rows if r[2] is not None]
    print('uncached tokens: mean %.0f p50 %.0f p90 %.0f; chunks/req mean %.2f'%(st.mean(un),sorted(un)[len(un)//2],sorted(un)[int(.9*len(un))],st.mean([max(1,-(-u//4096)) for u in un])))
a,b=143.0,0.60
cost=lambda k:a+b*k
def loss(seq,W=8):
    own=sum(cost(k) for k in seq)
    lk=sum(cost(max(seq[max(0,i-W+1):i+1])) for i in range(len(seq)))
    return lk/own, lk/len(seq), own/len(seq)
print('arrival order (1 batch/req): loss %.3f tick %.0f own %.0f'%loss(ctx))
# sorted-window orderings
for L in (4,8,16,32,48):
    out=[]; up=True
    for i in range(0,len(ctx),L):
        w=sorted(ctx[i:i+L], reverse=not up); up=not up; out+=w
    print('zigzag L=%d: loss %.3f tick %.0f'%(L,*loss(out)[:2]))
