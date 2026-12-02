# standalone check of the sweep logic on the timed-hour request stream
import json,sys,random,heapq
rows=[]
for l in open(sys.argv[1]):
    d=json.loads(l); m=d['metadata']
    if m.get('benchmark_phase')!='profiling': continue
    rows.append((m['request_start_ns']/1e9,(d['metrics'].get('usage_prompt_tokens') or {}).get('value',0)/1000))
rows.sort(); t0=rows[0][0]; rows=[(t-t0,c) for t,c in rows]
a,b,W=143.0,0.60,8
def sim(mode,scale=1.0):
    # single server, one batch per request, tick = cost(max ctx of last W served); arrivals scaled in time
    t=0.0;i=0;q=[];last=[];pos=0;up=True;waits=[];n=0
    arr=[(x*scale,c) for x,c in rows]
    while i<len(arr) or q:
        while i<len(arr) and arr[i][0]<=t: q.append(arr[i]); i+=1
        if not q: t=arr[i][0]; continue
        if mode=='fcfs': k=0
        else:
            aged=[j for j,(x,c) in enumerate(q) if t-x>60]
            if aged: k=min(aged,key=lambda j:q[j][0])
            else:
                ah=[j for j,(x,c) in enumerate(q) if (c>=pos if up else c<=pos)]
                if not ah: up=not up; ah=list(range(len(q)))
                k=min(ah,key=lambda j:(q[j][1] if up else -q[j][1]))
                pos=q[k][1]
        x,c=q.pop(k); last=(last+[c])[-W:]
        t+= (a+b*max(last))/1000; waits.append(t-x); n+=1
    waits.sort()
    return t, sum(waits)/n, waits[int(.9*n)], waits[-1]
for scale in (1.0,0.8,0.7,0.6):
    for mode in ('fcfs','sweep'):
        print('arrival x%.2f %-5s end %.0fs meanwait %.1f p90 %.1f max %.1f'%((1/scale,mode)+sim(mode,scale)))
