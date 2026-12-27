"""satur.py <run> [...]: what the prefill puts out in the seconds in which requests wait for it (first stage's 'Prefill batch' lines, first 900 s of the timed phase): launches and new tokens a second by the depth of the queue."""
import os,gzip,re,sys,collections,json,statistics as st
base=os.environ.get('BASE',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/'
sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
def load(run):
    A=min(json.loads(l)['metadata']['request_start_ns'] for l in open(f'{base}perreq/{run}.jsonl') if '"benchmark_phase":"profiling"' in l.replace(' ',''))/1e9%86400
    S=collections.defaultdict(lambda:[0,0,[],[]])
    for l in gzip.open(f'{base}stall/{run}.prefill.gz','rt',errors='ignore'):
        if 'Prefill batch' not in l or ' PP0 ' not in l[:48] or not l.startswith('[20'): continue
        t=sec(l[12:20])-A
        if not 0<=t<900: continue
        g=lambda k:(re.search(re.escape(k)+r': *([\d.]+)',l) or [0,'nan'])[1]
        s=S[int(t)]; s[0]+=1; s[1]+=int(float(g('#new-token'))); s[2].append(float(g('#queue-req'))); s[3].append(float(g('token usage') if 'token usage' in l else g('full token usage')))
    return S
if __name__=='__main__':
    B=((0,1),(1,3),(3,6),(6,11),(11,99))
    print('| run | '+' | '.join(f'queue {a}-{b-1}: seconds, launches/s, new tokens/s' for a,b in B)+' | queue of 3 or more, all | pool over 90% then |\n|'+'---|'*(len(B)+3))
    for run in sys.argv[1:]:
        S=load(run); out=[]; last=0; Q={}
        for s in range(900):
            if s in S: last=S[s][2][-1]; Q[s]=st.mean(S[s][2])
            else: Q[s]=last
        def agg(f):
            k=[s for s in range(900) if f(Q[s])]; n=len(k) or 1; return len(k),sum(S[s][0] for s in k if s in S)/n,sum(S[s][1] for s in k if s in S)/n
        for a,b in B: x=agg(lambda q:a<=q<b); out.append(f'{x[0]}, {x[1]:.2f}, {x[2]/1e3:.1f}K')
        x=agg(lambda q:q>=3); u=[max(S[s][3]) for s in S if Q[s]>=3 and S[s][3]]
        print(f"| {run} | "+' | '.join(out)+f' | {x[0]} s, {x[1]:.2f}, {x[2]/1e3:.1f}K | {100*sum(v>.9 for v in u)/max(1,len(u)):.0f}% |')
