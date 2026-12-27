"""waitsplit.py <name> [<name> ...]: where the requests that wait for a first token are, by Little's law. Run from ubench-muse.
Per run: requests waiting for a first token (client records), time-weighted bootstrap and engine queue of the first prefill
rank (batch lines), and the rest: admitted by the prefill, but no first token at the client yet."""
import re,sys,gzip,json,collections,subprocess
def sec(s): return int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
print('| run | requests/s | waiting for a first token | in bootstrap | in the engine queue | after admission | seconds a request: bootstrap | queue | after admission | sum = TTFT |\n|---|---|---|---|---|---|---|---|---|---|')
for n in sys.argv[1:]:
    t=open(f'stall/{n}.collect.txt').read(); a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t).groups(); A,B=sec(a),sec(b)
    R=[]
    for l in open(f'perreq/{n}.jsonl'):
        r=json.loads(l)
        if r['metadata']['benchmark_phase']=='profiling': R.append((r['metadata']['request_start_ns']/1e9,r['metadata']['request_end_ns']/1e9,(r['metrics'].get('time_to_first_token') or {}).get('value',0)/1e3))
    s0=min(r[0] for r in R); W=B-A; day=s0-s0%86400; A2,B2=day+A,day+B
    # requests waiting for a first token, integrated over the window itself
    wait=sum(max(0,min(s+f,B2)-max(s,A2)) for s,e,f in R)/W; lam=sum(A2<=s<=B2 for s,e,f in R)/W
    X=[];tag=None
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if l[:2]!='[2' or 'Prefill batch' not in l: continue
        h=l[:60]; tag=tag or (' PP0 ' if ' PP0 ' in h else ' TP0 EP0 ')
        if tag not in h: continue
        x=sec(l[12:20])
        if A<=x<=B: g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l)[1]); X.append((x,g('#bootstrap-req'),g('#queue-req')))
    c=collections.Counter(x[0] for x in X); s=collections.Counter(); T=[]
    for x in X: T.append(x[0]+s[x[0]]/c[x[0]]); s[x[0]]+=1
    w=T[-1]-T[0]; bs,q=[sum(X[i][k]*(T[i+1]-T[i]) for i in range(len(X)-1))/w for k in (1,2)]; rest=wait-bs-q
    print(f'| {n} | {lam:.2f} | {wait:.1f} | {bs:.1f} | {q:.1f} | **{rest:.1f}** | {bs/lam:.2f} | {q/lam:.2f} | **{rest/lam:.2f}** | {wait/lam:.2f} |')
