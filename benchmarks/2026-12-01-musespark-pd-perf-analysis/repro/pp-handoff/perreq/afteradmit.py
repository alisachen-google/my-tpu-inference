"""afteradmit.py <name> [...]: per request on a PP prefill, the time from its first checkpoint on the first stage to the first token at the client,
from the trace events (ev=bootstrap / ev=admit, one-second stamps) matched to the client's records by prompt length and time. The legacy queue field can include execution. Run from ubench-muse."""
import re,sys,gzip,json,collections,statistics as st
def sec(s): return int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
rx=re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP0 .*ev=(bootstrap|admit) room=(\d+) sid=(\w+) prompt=(\d+) device=(\d+) host=(\d+)(?: recalled=(\d+))?')
def rows(n):
    t=open(f'stall/{n}.collect.txt').read(); a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t).groups(); A,B=sec(a),sec(b)
    ev=collections.defaultdict(dict)
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if 'ev=bootstrap' not in l and 'ev=admit' not in l: continue
        m=rx.match(l)
        if m: x,k,room,sid,p,d,h,rec=m.groups(); ev[room].setdefault(k,(sec(x)+.5,int(p),int(d),int(h),int(rec or 0)))
    by=collections.defaultdict(list)
    for room,e in ev.items():
        if 'admit' in e and 'bootstrap' in e: by[e['admit'][1]].append((e['bootstrap'][0],e['admit'][0],e['admit'][2],e['admit'][3],e['bootstrap'][4],room))
    C=[json.loads(l) for l in open(f'perreq/{n}.jsonl')]; C=[r for r in C if r['metadata']['benchmark_phase']=='profiling']
    day=min(r['metadata']['request_start_ns'] for r in C)/1e9; day-=day%86400
    out=[];miss=0;used=set()
    for r in sorted(C,key=lambda r:r['metadata']['request_start_ns']):
        x=r['metrics']; s=r['metadata']['request_start_ns']/1e9-day; f=s+x['time_to_first_token']['value']/1e3; isl=int(x['input_sequence_length']['value'])
        c=[e for d in (0,) for e in by.get(isl+d,()) if s-1<=e[0] and e[1]<=f+1 and e[5] not in used]
        if not c: miss+=1; continue
        e=min(c,key=lambda e:e[0]); used.add(e[5])
        out.append(dict(s=s,f=f,boot=e[0]-s,queue=e[1]-e[0],after=f-e[1],isl=isl,dev=e[2],host=e[3],rec=e[4],new=isl-e[2]-e[3],osl=x['output_sequence_length']['value']))
    return out,miss,len(C)
if __name__=='__main__':
    for n in sys.argv[1:]:
        R,miss,tot=rows(n); m=lambda k,S=R:st.mean(r[k] for r in S); print(f'{n}: matched {len(R)} of {tot}; mean seconds: start to leaving bootstrap {m("boot"):.2f}, bootstrap to first checkpoint {m("queue"):.2f}, first checkpoint to first token {m("after"):.2f}, sum {m("boot")+m("queue")+m("after"):.2f}')
        q=sorted(r['after'] for r in R); print('  after first checkpoint p10/p50/p90/p99: '+' / '.join(f'{q[int(len(q)*p)]:.1f}' for p in(.1,.5,.9,.99)))
        for k,cuts in (('new',(0,1024,4096,8192,16384,65536,1e9)),('host',(-1,0,32768,65536,131072,262144,1e9)),('isl',(0,32768,65536,131072,262144,1e9))):
            print(f'  | {k} tokens | requests | mean {k} | after first checkpoint, s | share of all post-checkpoint time |')
            T=sum(r['after'] for r in R)
            for lo,hi in zip(cuts,cuts[1:]):
                S=[r for r in R if lo<r[k]<=hi] if k!='new' else [r for r in R if lo<=r[k]<hi]
                if S: print(f'  | {lo:.0f} to {hi:.0f} | {len(S)} | {m(k,S):.0f} | {m("after",S):.2f} | {100*sum(r["after"] for r in S)/T:.0f}% |')
