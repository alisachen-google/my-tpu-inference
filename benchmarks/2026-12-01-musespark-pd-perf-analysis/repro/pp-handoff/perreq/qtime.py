"""qtime.py <log> <start> <end>: first-rank batch lines, time weighted: engine queue and bootstrap queue, how long queue episodes last, new tokens/s in and out of them, and in-episode step make-up."""
import re,sys,gzip,collections
f,a,b=sys.argv[1:4]; sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:]); A,B=sec(a),sec(b); X=[]; tag=None
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]!='[2' or 'Prefill batch' not in l: continue
    h=l[:60]; tag=tag or (' PP0 ' if ' PP0 ' in h else ' TP0 EP0 ')
    if tag not in h: continue
    t=sec(l[12:20])
    if not A<=t<=B: continue
    g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l)[1]); X.append((t,g('#new-token'),g('#queue-req'),g('#bootstrap-req'),g('#new-seq'),g('#pending-token'),float(re.search(r'full token usage: ([\d.]+)',l)[1])))
n=len(X); 
# spread same-second lines evenly
c=collections.Counter(x[0] for x in X); s=collections.Counter(); T=[]
for x in X: T.append(x[0]+s[x[0]]/c[x[0]]); s[x[0]]+=1
bk=collections.defaultdict(lambda:[0,0.0,0,0,0.0])
name=lambda q:'0' if q==0 else '1-4' if q<5 else '5-14' if q<15 else '15-29' if q<30 else '30+'
for i in range(n-1):
    d=T[i+1]-T[i]; r=bk[name(X[i][2])]; r[0]+=1; r[1]+=d; r[2]+=X[i][1]; r[3]+=X[i][4]; r[4]+=X[i][6]*d
W=T[-1]-T[0]; print(f'{f.split("/")[-1]} mean queue by time {sum(X[i][2]*(T[i+1]-T[i]) for i in range(n-1))/W:.1f}, bootstrap {sum(X[i][3]*(T[i+1]-T[i]) for i in range(n-1))/W:.1f}')
print('| queue | share of time | launches/s | new tokens/s | tokens a step | KV pool use |')
for k in ('0','1-4','5-14','15-29','30+'):
    r=bk[k]
    if r[0]: print(f'| {k} | {100*r[1]/W:.0f}% | {r[0]/r[1]:.1f} | {r[2]/r[1]/1e3:.1f}K | {r[2]/r[0]:.0f} | {100*r[4]/r[1]:.0f}% |')
ep=[];st=None
for i in range(n):
    if X[i][2]>=5 and st is None: st=T[i]
    if X[i][2]<5 and st is not None: ep.append(T[i]-st); st=None
if ep: print('episodes with 5 or more queued:',len(ep),'mean %.0f s, longest %.0f s, together %.0f%% of time'%(sum(ep)/len(ep),max(ep),100*sum(ep)/W))
