"""volumes.py <run> [...]: what the KV tiers of a run moved in its timed phase, live (first rank): evicted from host RAM, pushed, recalled, and how many conversations each touched."""
import os,gzip,re,sys,collections,json
base=os.environ.get('BASE',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
def live(run):
    A=min(json.loads(l)['metadata']['request_start_ns'] for l in open(f'{base}perreq/{run}.jsonl') if '"benchmark_phase":"profiling"' in l.replace(' ',''))/1e9%86400
    C=collections.Counter()
    for l in gzip.open(f'{base}stall/{run}.prefill.gz','rt',errors='ignore'):
        if 'dram-offload-trace]' not in l or ' PP0 ' not in l: continue
        m=re.match(r'\[\S+ (\d\d:\d\d:\d\d) ',l)
        if not m: continue
        f=dict(re.findall(r'(\w+)=(\S+)',l)); e=f.get('ev'); t=float(f['at'])%86400-A if 'at' in f else S(m[1])-A; w='P' if t>=0 else 'W'; b='B' if 295<=t<345 else None
        for k in (w,b):
            if k is None: continue
            if e=='host_evict': C[k,'evicted']+=int(f['before'])-int(f['after']); C[k,'evictions']+=1
            elif e=='push_done': C[k,'pushed']+=int(f['len']); C[k,'pushes']+=1
            elif e=='recall_landed': C[k,'recalled']+=256*int(f['pages']); C[k,'recalls']+=1
            elif e=='admit': C[k,'prompt']+=int(f['prompt']); C[k,'chip']+=int(f['device']); C[k,'host']+=int(f['host']); C[k,'admits']+=1
    return C
if __name__=='__main__':
    K=('evicted','evictions','pushed','pushes','recalled','recalls','prompt','chip','host','admits')
    for w,name in (('P','timed phase'),('B','295 to 345 s'),('W','warm-up')):
        print(f'\n{name}\n| run | '+' | '.join(K)+' |\n|'+'---|'*(len(K)+1))
        for r in sys.argv[1:]:
            C=live(r); print(f'| {r} | '+' | '.join(f'{C[w,k]/1e6:.1f}M' if k in('evicted','pushed','recalled','prompt','chip','host') else str(C[w,k]) for k in K)+' |')
