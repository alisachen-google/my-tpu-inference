"""cachework.py <run> [<run> ...]: host time the PP8 prefill's scheduler spends on KV cache work, per launch, light load (60 to 300 s) against load (330 to 900 s).
Source: the 'Cache wait diag over 60s' line each stage prints once a minute ('<name> <count> / <ms> ms'; names nest, so they do not add up: evict_for_alloc holds
evict_pool_shortfalls and the waits below it; init_load_back holds load_back). Launches are the 'Prefill batch' lines of stage 0 in the same minute."""
import collections,gzip,json,re,sys
S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8]); base='/mnt/disks/scratch/alisachen/ubench-muse/stall/'
Z={'light':collections.Counter(),'load':collections.Counter()}; C={'light':collections.Counter(),'load':collections.Counter()}; T={'light':collections.Counter(),'load':collections.Counter()}; N=collections.Counter(); W=collections.Counter(); G={'light':collections.Counter(),'load':collections.Counter()}
def start(run):                                       # second of the day at which the timed phase began (first request of the client's profiling phase)
    t=min(r['metadata']['request_start_ns'] for l in open(f'/mnt/disks/scratch/alisachen/ubench-muse/perreq/{run}.jsonl') for r in [json.loads(l)] if r['metadata']['benchmark_phase']=='profiling')
    return int(t/1e9)%86400
stage=sys.argv[1][2:] if sys.argv[1].startswith('--') else 'PP0'; runs=[a for a in sys.argv[1:] if not a.startswith('--')]
for run in runs:
    A=start(run); L=[]; D=[]
    for l in gzip.open(base+run+'.prefill.gz','rt',errors='ignore'):
        if 'Prefill batch' not in l and 'Cache wait diag over' not in l: continue
        m=re.search(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) (PP\d) ',l)
        if not m: continue
        if 'Prefill batch' in l:
            if m[2]=='PP0': L.append(S(m[1])-A)
        elif m[2]==stage: D.append((S(m[1])-A,l))
    for t,l in D:
        k='light' if 120<=t<=300 else 'load' if 390<=t<=900 else None
        if not k: continue
        sec=int(re.search(r'over (\d+)s',l)[1]); n=sum(t-sec<=x<t for x in L); N[k]+=n; W[k]+=sec
        head=l.split('tokens:')[0].split('diag over')[1]
        for a,b,c in re.findall(r'(\w+) (\d+) / (\d+) ms',head): Z[k][a]+=int(c); C[k][a]+=int(b)
        for a,b in re.findall(r'(\w+) (\d+)',re.search(r'tokens: (.*?); stages',l)[1] if 'tokens: -' not in l else ''): T[k][a]+=int(b)
        for a,b in re.findall(r'(\w+) (\d+)',re.search(r'stages ms: (.*?)(;|$)',l)[1]): G[k][a]+=int(b)
print(f"{len(runs)} runs, {stage}: launches light {N['light']} in {W['light']} s, under load {N['load']} in {W['load']} s ({1e3*W['light']/N['light']:.0f} and {1e3*W['load']/N['load']:.0f} ms a launch)\n\n| cache work | ms a launch, light | ms a launch, load | calls a launch, load | ms a call, load | share of wall, load |\n|---|---|---|---|---|---|")
for a,_ in Z['load'].most_common(16): print(f"| {a} | {Z['light'][a]/N['light']:.1f} | {Z['load'][a]/N['load']:.1f} | {C['load'][a]/N['load']:.2f} | {Z['load'][a]/max(C['load'][a],1):.1f} | {Z['load'][a]/1e3/W['load']:.1%} |")
print('\nscheduler stages, ms a launch, light / load: '+', '.join(f"{a} {G['light'][a]/N['light']:.0f} / {G['load'][a]/N['load']:.0f}" for a,_ in G['load'].most_common(8)))
print('tokens a launch, light / load: '+', '.join(f"{a} {T['light'][a]/N['light']:,.0f} / {T['load'][a]/N['load']:,.0f}" for a,_ in T['load'].most_common(10)))
