"""pushspeed.py <run> [...]: how long a push to a decode's memory takes: proposal -> begun -> done, by pages, from the offload trace of stage 0."""
import os,gzip,re,sys,collections,statistics as st
base=os.environ.get('BASE',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/stall/'; S=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8])
P=[];Q=[];C=collections.Counter()
for run in sys.argv[1:]:
    prop={};beg={}
    for l in gzip.open(f'{base}{run}.prefill.gz','rt',errors='ignore'):
        if 'ev=push_' not in l or ' PP0 ' not in l or not re.match(r'\d\d:\d\d:\d\d',l[12:20]): continue
        t=S(l[12:20]); f=dict(re.findall(r'(\w+)=(\S+)',l.split('trace] ')[1])); e=f['ev']
        if e=='push_proposed': prop[f['sid'],f['len']]=t
        elif e=='push_begun':
            beg[f['seq']]=(t,int(f['pages']),f['sid']); C['inflight',int(f['pushes_inflight'])]+=1
            if (f['sid'],f['len']) in prop: Q.append(t-prop[f['sid'],f['len']])
        elif e=='push_done' and f.get('seq') in beg: b=beg[f['seq']]; P.append((b[1],t-b[0],f.get('ms') or f.get('elapsed_ms'),l if len(P)<2 else ''))
for p in P[:2]: print(p[3][:300].strip())
print(len(P),'pushes; proposal to start mean %.1f s'%st.mean(Q),'; in flight at start',{k[1]:v for k,v in sorted(C.items())})
for a,b in ((0,64),(64,256),(256,512),(512,1024),(1024,4096)):
    x=[p for p in P if a<=p[0]<b]
    if x: print(f'pages {a}-{b}: {len(x)} pushes, mean {st.mean(p[1] for p in x):.1f} s, p90 {sorted(p[1] for p in x)[int(.9*len(x))]} s, mean pages {st.mean(p[0] for p in x):.0f}')
