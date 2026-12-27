"""rowsheld.py <run> [<run> ...]: request rows the PP prefill holds at each launch under load (300 to 900 s), against its cap of 32, and the pool share, for launches whose
long prompt was cut to 1,024 tokens and stayed alone, and for all others. A row is held from 'release time - hold' to the release ('PP prefill row released' lines of stage 0)."""
import bisect,gzip,json,re,statistics as st,sys
base='/mnt/disks/scratch/alisachen/ubench-muse/'; S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
def start(run): return int(min(r['metadata']['request_start_ns'] for l in open(f'{base}perreq/{run}.jsonl') for r in [json.loads(l)] if r['metadata']['benchmark_phase']=='profiling')/1e9)%86400
alone,rest=[],[]
for run in sys.argv[1:]:
    A=start(run); on,off,L=[],[],[]
    for l in gzip.open(f'{base}stall/{run}.prefill.gz','rt',errors='ignore'):
        if ' PP0 ' not in l: continue
        m=re.search(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP0 ',l)
        if not m: continue
        t=S(m[1])-A
        if 'row released' in l:
            h=float(re.search(r'hold ([\d.]+) ms',l)[1])/1e3; off.append(t); on.append(t-h)
        elif 'Prefill batch' in l:
            f=lambda k: re.search(k+r': ([\d.]+)',l)
            L.append((t,int(f('#new-seq')[1]),int(f('#new-token')[1]),float(f('full token usage')[1]),int(f('#queue-req')[1])))
    on.sort(); off.sort()
    for t,seq,tok,pool,q in L:
        if not 300<=t<=900 or q<5: continue
        held=bisect.bisect_right(on,t)-bisect.bisect_right(off,t)
        (alone if seq==1 and tok==1024 else rest).append((held,pool,q))
for n,w in (('cut to 1,024 and alone',alone),('all other launches',rest)):
    h=sorted(x[0] for x in w); print(f"{n}: {len(w)} launches; rows held median {st.median(h):.0f}, p90 {h[int(.9*len(h))]}, longest {h[-1]}; at 30 or more {sum(x>=30 for x in h)/len(h):.1%}; pool median {st.median(x[1] for x in w):.2f}; pool under 0.85: {sum(x[1]<.85 for x in w)/len(w):.0%}; queue median {st.median(x[2] for x in w):.0f}")
lo=[x for x in alone if x[1]<.85]; print('alone with the pool under 0.85: rows held',sorted(x[0] for x in lo))
